"""Single entry point for every (model x channels x train-on x eval-on) combination.

Usage (once implemented):
    python scripts/run_experiment.py --model attnsleep --channels eeg_eog \\
        --train-on sc --eval-on st_placebo,st_temazepam

TODO (Jalon 3/4):
- argparse: --model (configs/model/*.yaml name), --channels (configs/channels/*.yaml),
  --train-on (configs/data/*.yaml), --eval-on (comma-separated list of configs/data/*.yaml).
- Compose the 3 configs, load/filter data/metadata/recordings.parquet via
  src/sleep_rem/data/composition.py, build train/val sets via splits.py.
- model = src.sleep_rem.models.registry.REGISTRY[model_name](**model_params)
- Train via src/sleep_rem/training/train.py (torch models) or train_classical.py
  (sklearn/xgboost) — or load an existing checkpoint for this exact combination if
  one is cached under results/runs/.
- For each --eval-on composition: evaluate, compute src/sleep_rem/evaluation/metrics.py,
  append one row to results/comparison_table.csv.
"""

if __name__ == "__main__":
    raise NotImplementedError("Jalon 3/4 — see TODOs above and doc/ARCHITECTURE.md")
