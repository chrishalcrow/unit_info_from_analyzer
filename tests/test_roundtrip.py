"""Round-trip tests on a small synthetic analyzer."""

import numpy as np
import pytest
import spikeinterface as si

from unit_info_from_analyzer import decimation_indices, export, read_unit

ALL_EXTENSIONS = ["random_spikes", "templates", "correlograms", "isi_histograms",
                  "spike_amplitudes", "spike_locations", "amplitude_scalings"]


def _make_analyzer(folder, extensions):
    recording, sorting = si.generate_ground_truth_recording(durations=[25.0], num_units=5, seed=0)
    analyzer = si.create_sorting_analyzer(sorting, recording, format="binary_folder", folder=folder, sparse=True)
    analyzer.compute(extensions)
    return analyzer


@pytest.fixture(scope="module")
def full_analyzer(tmp_path_factory):
    return _make_analyzer(tmp_path_factory.mktemp("full") / "analyzer", ALL_EXTENSIONS)


def test_roundtrip(full_analyzer, tmp_path):
    out = tmp_path / "session.zarr"
    export(full_analyzer.folder, out, session_id="s1", max_spikes=50)

    ccgs, _ = full_analyzer.get_extension("correlograms").get_data()
    isis, _ = full_analyzer.get_extension("isi_histograms").get_data()
    for unit_index, unit_id in enumerate(full_analyzer.unit_ids):
        unit = read_unit(out, unit_id)
        assert unit["session_id"] == "s1"
        assert unit["unit_id"] == unit_id

        channel_indices = full_analyzer.sparsity.unit_id_to_channel_indices[unit_id]
        np.testing.assert_array_equal(unit["channel_ids"], np.asarray(full_analyzer.channel_ids)[channel_indices])
        np.testing.assert_array_equal(unit["channel_locations"], full_analyzer.get_channel_locations()[channel_indices])
        assert unit["template"].shape[1] == len(channel_indices)

        np.testing.assert_array_equal(unit["acg"], ccgs[unit_index, unit_index])
        np.testing.assert_array_equal(unit["isi"], isis[unit_index])

        n = len(unit["spike_times"])
        assert n == min(50, unit["num_spikes"])
        for field in ["amplitudes", "depths", "scalings"]:
            assert len(unit[field]) == n


def test_missing_extension(tmp_path):
    analyzer = _make_analyzer(tmp_path / "analyzer", ["random_spikes", "templates", "spike_amplitudes"])
    out = tmp_path / "session.zarr"
    export(analyzer.folder, out, session_id="s1")

    unit = read_unit(out, analyzer.unit_ids[0])
    assert "template" in unit and "amplitudes" in unit
    for field in ["acg", "isi", "depths", "scalings"]:
        assert field not in unit
    assert set(unit["missing_extensions"]) == {"correlograms", "isi_histograms",
                                               "spike_locations", "amplitude_scalings"}


def test_decimation():
    np.testing.assert_array_equal(decimation_indices(10, 50), np.arange(10))
    inds = decimation_indices(10_000, 50)
    assert len(inds) == 50 and inds[0] == 0 and inds[-1] == 9_999


def test_firing_rate(full_analyzer, tmp_path):
    out = tmp_path / "session.zarr"
    export(full_analyzer.folder, out, session_id="s1", fr_bin_s=10.0)
    for unit_id in full_analyzer.unit_ids:
        unit = read_unit(out, unit_id)
        assert unit["fr_bin_edges"][-1] == pytest.approx(full_analyzer.get_total_duration())
        total = np.sum(unit["firing_rate"] * np.diff(unit["fr_bin_edges"]))
        assert total == pytest.approx(unit["num_spikes"])
