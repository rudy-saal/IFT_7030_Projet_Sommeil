"""Jalon 2 — raw EDF -> cache (.npz per night) + builds data/metadata/recordings.parquet.

TODO:
- Discover SC records (sleep-cassette/*-PSG.edf + matching *-Hypnogram.edf, subject_id
  = filename[3:5], night = filename[5]) and ST records (sleep-telemetry/, same pattern
  with ST7 prefix).
- Join against SC-subjects.xls / ST-subjects.xls (see src/sleep_rem/data/composition.py
  docstring for the exact read_excel call needed for ST-subjects.xls's merged headers)
  to build the `condition` column (None for SC, placebo/temazepam for ST).
- Write data/metadata/recordings.parquet: one row per night
  (subject_id, dataset, condition, night, filepath).
- For each row, call src/sleep_rem/data/edf_loader.build_record_arrays and cache the
  result to data/processed/<record_id>.npz (skip if already cached, unless --force).
- Print sanity counters at the end: total epochs kept per subset, REM fraction per
  subset (expect ~20%), any record with 0 kept epochs (flag, don't silently skip).

Do NOT run this at full scale before Jalon 1 (notebooks/00_eda_hypnogram_vs_signal.ipynb)
has visually confirmed the epoching logic on one record.
"""

if __name__ == "__main__":
    raise NotImplementedError("Jalon 2 — see TODOs above and doc/ARCHITECTURE.md")