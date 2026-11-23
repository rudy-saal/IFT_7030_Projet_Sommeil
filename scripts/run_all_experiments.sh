#!/usr/bin/env bash
# Jalon 4 — loop over the full (model x channels) grid, each evaluated on
# sc test-split + st_placebo + st_temazepam, for the final report tables/figures.
# TODO: fill in once every model in configs/model/ has a working run_experiment.py path.
set -euo pipefail

MODELS=(classical_lr xgboost cnn1d attnsleep)
CHANNELS=(eeg_only eog_only eeg_eog)

for model in "${MODELS[@]}"; do
  for channels in "${CHANNELS[@]}"; do
    # --eval-on inclut "sc" (son split "test", voir configs/data/sc.yaml) en plus des
    # 2 jeux de généralisation ST: Sans ça on n'aurait jamais de mesure de
    # performance "à la maison" (même distribution que l'entraînement) à comparer
    # au score de généralisation sur ST, ce qui a été repéré en review de code
    # comme manquant (point 9, review de Mathieu du 2026-11-19) avant que ce
    # script soit fonctionnel
    python scripts/run_experiment.py \
      --model "$model" --channels "$channels" \
      --train-on sc --eval-on sc,st_placebo,st_temazepam
  done
done
