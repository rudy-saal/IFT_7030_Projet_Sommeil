"""TODO (Jalon 2): once composition.py + recordings.parquet exist —
- test that st_placebo.yaml + st_temazepam.yaml compositions partition ST exactly
  (22 + 22 = 44, no overlap, no record left out).
- test that sc.yaml composition never splits a subject_id across train/val/test
  (the main anti-leakage assertion, see the plan's verification section).
"""
