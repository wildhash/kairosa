# SYNTHETIC test fixtures

The CSV files in this directory are **synthetic** (deterministic math from
`generate_synthetic.py`), **not real market data**. They are small files
used only by the test suite to exercise the bundled-data code path offline.

Real data is downloaded locally with `kairosa fetch-data` and is gitignored.
