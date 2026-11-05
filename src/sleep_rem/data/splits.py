"""Subject-level SC train/val/test split; ST placebo/temazepam partition.

TODO (Jalon 2):
- split_sc_by_subject(recordings_df, train=0.7, val=0.15, test=0.15, seed=SEED):
  group by subject_id (the 2-digit code, NOT the full record id — see Jalon 0 finding
  that SC4001/SC4002 are the same subject, different nights), shuffle subject groups
  with the fixed seed, assign whole subjects to exactly one split.
  MUST assert no subject_id appears in more than one split (this is the main
  leakage gate — see the plan's "controle anti-fuite" verification step).
- ST split is just a filter on the `condition` column (built in Jalon 0/2 from the
  ST-subjects.xls join) — no grouping logic needed, see composition.py instead.
- Cache the resulting record_id -> split_name mapping to disk so every run reuses
  the exact same split (reproducibility).
"""
