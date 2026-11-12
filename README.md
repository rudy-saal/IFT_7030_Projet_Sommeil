# IFT_7030_Projet_Sommeil

Détection REM vs non-REM sur Sleep-EDF Expanded — projet de session IFT-7030. Voir `doc/ARCHITECTURE.md` pour le contexte complet (objectifs, retours des TAs, architecture AttnSleep) avant de contribuer.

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

Copier `configs/paths.example.yaml` vers `configs/paths.local.yaml` (gitignored) et y mettre le chemin local vers le dataset Sleep-EDF Expanded extrait (il faut l'avoir téléchargé vous-même au préalable — PhysioNet, ~8.2 GB, pas dans ce repo).

**Construire votre cache local** (obligatoire avant de pouvoir utiliser `composition.py` ou écrire/tester un modèle) :
```bash
python scripts/preprocess.py
```
Prend environ 7 minutes sur un dataset complet. Construit `data/metadata/recordings.parquet` (déjà versionné dans le repo, donc normalement déjà à jour après un `git pull` — ce script le régénère quand même) et surtout `data/processed/*.npz` (le cache des 197 nuits prétraitées, **~3.4 GB, gitignored** — chacun doit le générer soi-même, ce n'est pas dans git).

**Valider que votre setup fonctionne** : `pytest` — si tout passe (la suite complète inclut des tests qui lisent le vrai cache), votre environnement est prêt pour le Jalon 3.

## Structure

- `configs/{data,channels,model}/` — 3 axes indépendants (composition du dataset, canaux, modèle), composés par `scripts/run_experiment.py`.
- `src/sleep_rem/` — pipeline (data, features, models, training, evaluation).
- `scripts/` — `preprocess.py` (construit le cache + `recordings.parquet`), `run_experiment.py` (point d'entrée unique), `run_all_experiments.sh` (grille complète).
- `results/comparison_table.csv` — une ligne par run, alimente les tableaux/figures du rapport.

## Jalon 3 — implémenter les modèles

Voir `doc/ARCHITECTURE.md` sections 3-6 pour les specs (familles de modèles, hyperparamètres AttnSleep) et le fichier de plan pour le détail des étapes par piste. Point d'entrée commun pour charger des données d'entraînement, une fois votre cache construit (voir ci-dessus) :

```python
from sleep_rem.data.composition import get_split_arrays, get_split_dataset

# Piste classique/XGBoost : matrice numpy
arrays = get_split_arrays("sc", "train", "eeg_eog")  # {"signals", "labels", "record_id_per_epoch"}

# Piste CNN1D/AttnSleep : Dataset PyTorch
dataset = get_split_dataset("sc", "val", "eeg_eog")
```

Pour évaluer : `src/sleep_rem/evaluation/metrics.py::compute_metrics(y_true, y_pred)` et `majority_class_floor(y_true)` — tout modèle doit battre ce plancher.

## État actuel

- ✅ Jalon 0 : structure des `.xls` de métadonnées confirmée.
- ✅ Jalon 1 : pipeline EDF complet et testé, validé visuellement.
- ✅ Jalon 2 : cache complet (197 nuits), `recordings.parquet`, splits.
- 🔄 Jalon 3 (en cours) : `composition.py` et `metrics.py` prêts. Reste : baseline+XGBoost, CNN1D+harnais d'entraînement, AttnSleep (voir `doc/ARCHITECTURE.md` et le fichier de plan).