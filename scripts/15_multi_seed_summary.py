"""Résume la répétition multi-seed (scripts/14_multi_seed_grid.py) en
moyenne/écart-type du macro-F1 par (modèle, canaux, eval_on)

Combine 2 sources pour obtenir 5 points de mesure par combinaison :
  1. Le run OFFICIEL (non-seedé, `results/comparison_table.csv`), un tirage
     aléatoire valide mais non reproductible et non documenté (voir
     scripts/14_multi_seed_grid.py pour le constat complet sur l'absence de
     contrôle du hasard avant ce chantier)
  2. Les 4 seeds additionnels 43/44/45/46 (`results/multi_seed_grid.csv`).

Produit `results/multi_seed_summary.csv` (une ligne par modèle x canaux x
eval_on, colonnes mean_macro_f1/std_macro_f1/min/max/n), utilisé par
scripts/04_generate_report_figures.py (fig7/table6)

Usage (depuis la racine du projet, avec le venv actif)
    python scripts/15_multi_seed_summary.py
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.stdout.reconfigure(encoding="utf-8")

REPO_ROOT = Path(__file__).resolve().parents[1]
RESULTS_DIR = REPO_ROOT / "results"
COMPARISON_TABLE_PATH = RESULTS_DIR / "comparison_table.csv"
MULTI_SEED_GRID_PATH = RESULTS_DIR / "multi_seed_grid.csv"
OUT_PATH = RESULTS_DIR / "multi_seed_summary.csv"

MODEL_ORDER = ["classical_lr", "classical_rf", "xgboost", "cnn1d", "attnsleep", "tinysleepnet", "mamba"]
CHANNEL_ORDER = ["eeg_only", "eog_only", "eeg_eog"]
EVAL_ORDER = ["sc", "st_placebo", "st_temazepam"]
EXPECTED_N = 5  # 1 run officiel + 4 seeds additionnels (43/44/45/46)


def main() -> None:
    official = pd.read_csv(COMPARISON_TABLE_PATH)
    multi_seed = pd.read_csv(MULTI_SEED_GRID_PATH)

    rows = []
    for model in MODEL_ORDER:
        for channels in CHANNEL_ORDER:
            for eval_on in EVAL_ORDER:
                official_row = official[
                    (official["model"] == model) & (official["channels"] == channels)
                    & (official["train_on"] == "sc") & (official["eval_on"] == eval_on)
                ]
                seeded_rows = multi_seed[
                    (multi_seed["model"] == model) & (multi_seed["channels"] == channels)
                    & (multi_seed["eval_on"] == eval_on)
                ]
                values = list(official_row["macro_f1"].values) + list(seeded_rows["macro_f1"].values)
                if len(values) != EXPECTED_N:
                    raise RuntimeError(
                        f"{model}/{channels}/{eval_on} : {len(values)} valeurs trouvées, {EXPECTED_N} attendues "
                        "- la répétition multi-seed (scripts/14_multi_seed_grid.py) est-elle bien terminée ?"
                    )
                rows.append({
                    "model": model, "channels": channels, "eval_on": eval_on, "n": len(values),
                    "mean_macro_f1": float(np.mean(values)),
                    "std_macro_f1": float(np.std(values, ddof=1)),
                    "min_macro_f1": float(np.min(values)),
                    "max_macro_f1": float(np.max(values)),
                })

    table = pd.DataFrame(rows)
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(OUT_PATH, index=False)
    print(f"Résultats écrits dans {OUT_PATH}")
    print(table.to_string(index=False))

    print("\n--- Statistiques globales sur l'écart-type ---")
    print(f"Écart-type moyen (63 combinaisons) : {table['std_macro_f1'].mean():.4f}")
    worst = table.loc[table["std_macro_f1"].idxmax()]
    print(f"Écart-type maximal : {worst['std_macro_f1']:.4f} ({worst['model']}/{worst['channels']}/{worst['eval_on']})")


if __name__ == "__main__":
    main()
