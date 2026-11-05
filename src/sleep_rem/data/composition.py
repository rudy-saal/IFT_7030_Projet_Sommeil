"""Filter data/metadata/recordings.parquet according to a configs/data/*.yaml composition.

TODO (Jalon 2, after recordings.parquet exists):
- load_composition_config(name: str) -> dict: read configs/data/{name}.yaml
  (expects a pandas query-style "filter" string and a "split" field).
- apply_composition(recordings_df, config) -> pd.DataFrame: recordings_df.query(config["filter"]).
- Adding a new composition (e.g. sc_plus_st.yaml) must require zero code changes here —
  only a new YAML file.

Jalon 0 findings (confirmed, see doc/ARCHITECTURE.md section 2) that this module's
recordings.parquet-building step (in scripts/preprocess.py) must account for:
- ST-subjects.xls has 2 merged header rows, not 1 — must be read with
  `pd.read_excel(path, engine="xlrd", header=None, skiprows=2,
  names=["subject", "age", "sex", "placebo_night", "placebo_lights_off",
  "temazepam_night", "temazepam_lights_off"])`. 22 subjects, ids
  [1,2,4,5,...,22,24] (gaps at 3 and 23). `condition` column = "placebo" if the
  recording's night number == placebo_night, else "temazepam" (verified
  complementary: placebo_night + temazepam_night == 3 for all 22 subjects).
- SC-subjects.xls subject ids range 0-82 with gaps (78 unique subjects, not a
  contiguous 0-77 range) and 3 subjects (13, 36, 52) have only 1 night instead
  of 2 — do not assume every SC subject contributes exactly 2 rows.
"""
