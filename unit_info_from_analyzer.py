"""Repackage a spikeinterface SortingAnalyzer into a per-unit zarr store.

Each unit gets its own self-contained group, so reading one unit is fast
(locally or from S3):

    <session_id>.zarr/
        attrs                       session_id, analyzer_path, sampling_frequency,
                                    total_duration_s, unit_ids, missing_extensions, ...
        unit_<unit_id>/
            attrs                   unit_id, session_id, sampling_frequency, num_spikes,
                                    num_spikes_saved, missing_extensions
            channel_ids             (n_sparse_ch,)
            channel_locations       (n_sparse_ch, 2)
            template                (n_samples, n_sparse_ch)   average template
            acg_bins, acg           (n_bins + 1,), (n_bins,)   bin edges in ms
            isi_bins, isi           (n_bins + 1,), (n_bins,)   bin edges in ms
            spike_times             (<= max_spikes,)   seconds
            amplitudes              (<= max_spikes,)
            depths                  (<= max_spikes,)   y from spike_locations
            scalings                (<= max_spikes,)
            fr_bin_edges            (n_fr_bins + 1,)   seconds
            firing_rate             (n_fr_bins,)       Hz

Nothing is computed on the analyzer. If an extension is missing, the fields
that depend on it are skipped and reported, and the export carries on.
Recordings are assumed to have a single segment.
"""

from __future__ import annotations

import argparse

import numpy as np
import zarr

# Which extension each output field depends on. Fields from a missing
# extension are left out of every unit group.
EXTENSION_FIELDS = {
    "templates": ["template"],
    "correlograms": ["acg_bins", "acg"],
    "isi_histograms": ["isi_bins", "isi"],
    "spike_amplitudes": ["amplitudes"],
    "spike_locations": ["depths"],
    "amplitude_scalings": ["scalings"],
}

# Spike-level extensions: (extension name, output field)
SPIKE_EXTENSIONS = {
    "spike_amplitudes": "amplitudes",
    "spike_locations": "depths",
    "amplitude_scalings": "scalings",
}


def check_extensions(analyzer) -> tuple[list[str], list[str]]:
    """Return (available, missing) extension names, and print the missing ones."""
    available = [name for name in EXTENSION_FIELDS if analyzer.has_extension(name)]
    missing = [name for name in EXTENSION_FIELDS if name not in available]
    for name in missing:
        print(f"Extension '{name}' not found: skipping {', '.join(EXTENSION_FIELDS[name])}")
    return available, missing


def load_session_data(analyzer, available: list[str]) -> dict:
    """Load each extension's data once, so per-unit extraction is just slicing.

    Returns a dict with the spike vector, per-unit spike indices and any
    available extension arrays (all units).
    """
    sorting = analyzer.sorting
    assert sorting.get_num_segments() == 1, "Only single-segment recordings are supported"

    data = {
        "spike_samples": sorting.to_spike_vector()["sample_index"],
        # indices into the spike vector, per unit, for segment 0
        "spike_indices": sorting.get_spike_vector_to_indices()[0],
    }

    if "templates" in available:
        data["templates"] = analyzer.get_extension("templates").get_templates(operator="average")

    if "correlograms" in available:
        ccgs, bins = analyzer.get_extension("correlograms").get_data()
        # keep only the autocorrelograms (the diagonal), shape (num_units, num_bins)
        data["acgs"] = np.asarray(ccgs[np.arange(len(analyzer.unit_ids)), np.arange(len(analyzer.unit_ids))])
        data["acg_bins"] = np.asarray(bins)

    if "isi_histograms" in available:
        isis, bins = analyzer.get_extension("isi_histograms").get_data()
        data["isis"] = np.asarray(isis)
        data["isi_bins"] = np.asarray(bins)

    if "spike_amplitudes" in available:
        data["amplitudes"] = np.asarray(analyzer.get_extension("spike_amplitudes").get_data())
    if "spike_locations" in available:
        data["depths"] = np.asarray(analyzer.get_extension("spike_locations").get_data()["y"])
    if "amplitude_scalings" in available:
        data["scalings"] = np.asarray(analyzer.get_extension("amplitude_scalings").get_data())

    return data


def decimation_indices(n_spikes: int, max_spikes: int) -> np.ndarray:
    """Evenly spaced spike indices, at most max_spikes of them."""
    if n_spikes <= max_spikes:
        return np.arange(n_spikes)
    return np.unique(np.linspace(0, n_spikes - 1, max_spikes).round().astype(int))


def get_unit_channels(analyzer, unit_id) -> tuple[np.ndarray, np.ndarray]:
    """Sparse channel_ids and channel_locations for one unit.

    If the analyzer is dense, every channel is returned.
    """
    if analyzer.sparsity is None:
        channel_indices = np.arange(analyzer.get_num_channels())
    else:
        channel_indices = analyzer.sparsity.unit_id_to_channel_indices[unit_id]
    channel_ids = np.asarray(analyzer.channel_ids)[channel_indices]
    channel_locations = analyzer.get_channel_locations()[channel_indices]
    return channel_ids, channel_locations


def get_template(analyzer, session_data: dict, unit_index: int, unit_id) -> np.ndarray:
    """Average template on the unit's sparse channels, (n_samples, n_sparse_ch)."""
    template = session_data["templates"][unit_index]
    if analyzer.sparsity is not None:
        template = template[:, analyzer.sparsity.unit_id_to_channel_indices[unit_id]]
    return template


def get_acg(session_data: dict, unit_index: int) -> tuple[np.ndarray, np.ndarray]:
    """The unit's autocorrelogram (diagonal of the correlograms extension) and its bin edges (ms)."""
    return session_data["acgs"][unit_index], session_data["acg_bins"]


def get_isi(session_data: dict, unit_index: int) -> tuple[np.ndarray, np.ndarray]:
    """The unit's ISI histogram and its bin edges (ms)."""
    return session_data["isis"][unit_index], session_data["isi_bins"]


def get_spike_data(analyzer, session_data: dict, unit_id, available: list[str], max_spikes: int) -> dict:
    """Decimated spike_times, plus amplitudes / depths / scalings where available.

    All arrays use the same decimation indices.
    """
    unit_spike_indices = session_data["spike_indices"][unit_id]
    keep = unit_spike_indices[decimation_indices(len(unit_spike_indices), max_spikes)]

    spike_data = {"spike_times": session_data["spike_samples"][keep] / analyzer.sampling_frequency}
    for extension_name, field in SPIKE_EXTENSIONS.items():
        if extension_name in available:
            spike_data[field] = session_data[field][keep]
    return spike_data


def get_firing_rate(analyzer, session_data: dict, unit_id, bin_s: float) -> tuple[np.ndarray, np.ndarray]:
    """Firing rate (Hz) in bins of bin_s seconds over the whole recording.

    The last bin is shorter if the duration is not a multiple of bin_s; its
    rate is divided by its true width.
    """
    duration = analyzer.get_total_duration()
    bin_edges = np.arange(0, duration, bin_s)
    bin_edges = np.append(bin_edges, duration)

    spike_times = session_data["spike_samples"][session_data["spike_indices"][unit_id]] / analyzer.sampling_frequency
    counts, _ = np.histogram(spike_times, bins=bin_edges)
    return bin_edges, counts / np.diff(bin_edges)


def extract_unit(analyzer, session_data: dict, unit_id, session_id: str, available: list[str],
                 missing: list[str], max_spikes: int, fr_bin_s: float) -> tuple[dict, dict]:
    """Gather everything for one unit. Returns (arrays, attrs)."""
    unit_index = analyzer.sorting.id_to_index(unit_id)

    arrays = {}
    arrays["channel_ids"], arrays["channel_locations"] = get_unit_channels(analyzer, unit_id)

    if "templates" in available:
        arrays["template"] = get_template(analyzer, session_data, unit_index, unit_id)
    if "correlograms" in available:
        arrays["acg"], arrays["acg_bins"] = get_acg(session_data, unit_index)
    if "isi_histograms" in available:
        arrays["isi"], arrays["isi_bins"] = get_isi(session_data, unit_index)

    arrays.update(get_spike_data(analyzer, session_data, unit_id, available, max_spikes))
    arrays["fr_bin_edges"], arrays["firing_rate"] = get_firing_rate(analyzer, session_data, unit_id, fr_bin_s)

    attrs = {
        "unit_id": _to_json(unit_id),
        "session_id": session_id,
        "sampling_frequency": float(analyzer.sampling_frequency),
        "num_spikes": int(len(session_data["spike_indices"][unit_id])),
        "num_spikes_saved": int(len(arrays["spike_times"])),
        "missing_extensions": missing,
    }
    return arrays, attrs


def write_unit(root: zarr.Group, unit_id, arrays: dict, attrs: dict) -> None:
    """Write one unit's arrays and attributes to group unit_<unit_id> of root."""
    group = root.create_group(f"unit_{unit_id}")
    for name, array in arrays.items():
        array = np.asarray(array)
        if array.dtype.kind in "OU":
            # channel ids may be numpy unicode or object; store as fixed-width strings
            array = array.astype(str)
        group.create_array(name, data=array)
    group.attrs.update(attrs)


def export(analyzer_path, out_path, session_id: str,
           max_spikes: int = 500, fr_bin_s: float = 10.0, storage_options: dict | None = None) -> None:
    """Load the analyzer, check extensions, write every unit, consolidate metadata.

    out_path can be a local path or an S3 URL (s3://bucket/prefix/<session>.zarr).
    storage_options are passed to fsspec (e.g. credentials, endpoint_url).
    """
    import spikeinterface as si

    analyzer = si.load_sorting_analyzer(analyzer_path, load_extensions=True)
    available, missing = check_extensions(analyzer)
    session_data = load_session_data(analyzer, available)

    root = zarr.open_group(str(out_path), mode="w", storage_options=storage_options)
    root.attrs.update({
        "session_id": session_id,
        "analyzer_path": str(analyzer_path),
        "sampling_frequency": float(analyzer.sampling_frequency),
        "total_duration_s": float(analyzer.get_total_duration()),
        "unit_ids": [_to_json(u) for u in analyzer.unit_ids],
        "max_spikes": max_spikes,
        "fr_bin_s": fr_bin_s,
        "missing_extensions": missing,
    })

    for unit_id in analyzer.unit_ids:
        arrays, attrs = extract_unit(analyzer, session_data, unit_id, session_id,
                                     available, missing, max_spikes, fr_bin_s)
        write_unit(root, unit_id, arrays, attrs)

    zarr.consolidate_metadata(root.store)
    print(f"Wrote {len(analyzer.unit_ids)} units to {out_path}")


def read_unit(store_path, unit_id, storage_options: dict | None = None) -> dict:
    """Fast-access side: read one unit's arrays and attributes into a dict."""
    root = zarr.open_consolidated(str(store_path), mode="r", storage_options=storage_options)
    group = root[f"unit_{unit_id}"]
    unit = dict(group.attrs)
    for name, array in group.arrays():
        unit[name] = array[...]
    return unit


def _to_json(value):
    """Convert numpy scalars (e.g. unit ids) to plain python for zarr attrs."""
    return value.item() if isinstance(value, np.generic) else value


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("analyzer_path")
    parser.add_argument("out_path", help="local path or s3:// URL of the output .zarr")
    parser.add_argument("--session-id", required=True)
    parser.add_argument("--max-spikes", type=int, default=5000)
    parser.add_argument("--fr-bin-s", type=float, default=10.0)
    args = parser.parse_args()
    export(args.analyzer_path, args.out_path, args.session_id,
           max_spikes=args.max_spikes, fr_bin_s=args.fr_bin_s)


if __name__ == "__main__":
    main()
