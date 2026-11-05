# IFT_7030_Projet_Sommeil

Détection REM vs non-REM sur Sleep-EDF Expanded — projet de session IFT-7030. Voir `doc/PROJECT_CONTEXT.md` pour le contexte complet (objectifs, retours des TAs, architecture AttnSleep) avant de contribuer.

## Setup

```bash
py -3.10 -m venv .venv
.venv\Scripts\activate          # Windows
pip install -r requirements.txt
pip install -e .                # installe src/sleep_rem en editable
```

Pour le GPU (RTX 2080 Ti / CUDA 12.6), installer torch séparément :
```bash
pip install torch --index-url https://download.pytorch.org/whl/cu126
```

Copier `configs/paths.example.yaml` vers `configs/paths.local.yaml` (gitignored) et y mettre le chemin local vers le dataset Sleep-EDF Expanded extrait.

## Structure

- `configs/{data,channels,model}/` — 3 axes indépendants (composition du dataset, canaux, modèle), composés par `scripts/run_experiment.py`.
- `src/sleep_rem/` — pipeline (data, features, models, training, evaluation).
- `scripts/` — `preprocess.py` (construit le cache + `recordings.parquet`), `run_experiment.py` (point d'entrée unique), `run_all_experiments.sh` (grille complète).
- `results/comparison_table.csv` — une ligne par run, alimente les tableaux/figures du rapport.

## État actuel

- ✅ Jalon 0 : structure des `.xls` de métadonnées confirmée (voir `doc/PROJECT_CONTEXT.md` section 2).
- ⬜ Jalon 1 : smoke test sur un sujet SC (`notebooks/00_eda_hypnogram_vs_signal.ipynb`).
- ⬜ Jalon 2+ : voir les TODO dans `src/sleep_rem/` et `scripts/`.