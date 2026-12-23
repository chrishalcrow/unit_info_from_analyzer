# unit_info_from_analyzer

Repackages a spikeinterface `SortingAnalyzer` into one zarr store per session,
with one self-contained group per unit, for fast per-unit access (locally or on S3).

Nothing is computed: missing extensions are reported and their fields skipped.
Single-segment recordings only.

## Usage

```bash
pip install -e .            # or .[s3] to write straight to S3
unit-info-from-analyzer path/to/analyzer out/session_01.zarr --session-id session_01
```

```python
from unit_info_from_analyzer import read_unit
unit = read_unit("s3://bucket/units/session_01.zarr", unit_id=12)
```

## Per-unit contents

| Field | Source extension |
|---|---|
| `unit_id`, `session_id` (attrs) | – |
| `channel_ids`, `channel_locations` | sparsity + probe |
| `template` | `templates` |
| `acg_bins`, `acg` | `correlograms` (diagonal) |
| `isi_bins`, `isi` | `isi_histograms` |
| `spike_times` | sorting (decimated) |
| `amplitudes` | `spike_amplitudes` (decimated) |
| `depths` | `spike_locations` y (decimated) |
| `scalings` | `amplitude_scalings` (decimated) |
| `fr_bin_edges`, `firing_rate` | sorting, 10 s bins |
