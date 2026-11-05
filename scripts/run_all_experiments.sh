#!/usr/bin/env bash
# Jalon 4 — loop over the full (model x channels) grid, each evaluated on
# sc test-split + st_placebo + st_temazepam, for the final report tables/figures.
# TODO: fill in once every model in configs/model/ has a working run_experiment.py path.
set -euo pipefail

MODELS=(classical_lr xgboost cnn1d attnsleep)
CHANNELS=(eeg_only eog_only eeg_eog)

for model in "${MODELS[@]}"; do
  for channels in "${CHANNELS[@]}"; do
    python scripts/run_experiment.py \
      --model "$model" --channels "$channels" \
      --train-on sc --eval-on st_placebo,st_temazepam
  done
done
