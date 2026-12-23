"""Répétition multi-seed de la grille complète

**Constat de départ (important):**
Avant ce script, AUCUN entraînement officiel du projet ne contrôlait explicitement le hasard.
Ni `run_experiment.py` (les modèles torch (CNN1D/AttnSleep) n'appelaient jamais `torch.manual_seed`,
et les modèles classiques, LogisticRegression/RandomForest/XGBoost, n'avaient
pas de `random_state` explicite dans leurs factories), ni `scripts/13_train_mamba_sleep.py`
(aucun seed du tout).
Seule exception partielle: `scripts/12_train_tinysleepnet.py`
avait un `rng` seedé à 42 en dur, mais SEULEMENT pour l'ordre de shuffle des
mini-batches, pas pour l'init des poids du modèle (jamais seedée non plus).

Chaque run "officiel" (`results/comparison_table.csv`) représente donc déjà un
tirage aléatoire valide, mais non reproductible et non documenté, on ne peut
pas le "refaire exactement", seulement en tirer d'autres pour estimer la
variance autour de lui

Changements apportés (tous rétrocompatibles, défaut = comportement inchangé):
  - `src/sleep_rem/models/classical.py`/`xgboost_model.py`: `random_state`
    ajouté aux 3 factories classiques (défaut `None`, AUCUN effet pour
    `classical_lr`, solveur 'lbfgs' déterministe pour une classification
    binaire - un effet réel pour `classical_rf`/`xgboost`)
  - `scripts/run_experiment.py::train_or_load_model()`: Nouveau paramètre
    `seed` (défaut `None`), `torch.manual_seed`/`torch.cuda.manual_seed_all`
    avant construction du modèle/des DataLoaders pour la famille "torch",
    passé comme `random_state` à la factory pour la famille "classical"
  - `scripts/12_train_tinysleepnet.py::train_tinysleepnet()`: `seed` (défaut
    42, inchangé) contrôle maintenant AUSSI l'init des poids (pas seulement
    le `rng` de shuffle, comme avant)
  - `scripts/13_train_mamba_sleep.py::train_mamba()`: `seed` (défaut `None`,
    inchangé) controle l'init des poids, Mamba n'a pas de shuffle de nuits
    (voir `run_epoch()` de ce module), donc c'est la SEULE source de variance
    contrôlée pour ce modèle

Portée: La grille COMPLÈTE (3 configs de canaux x 7
modèles x 3 jeux d'évaluation, même structure que `comparison_table.csv`),
répétée avec **4 seeds additionnels** (43/44/45/46) en plus du run officiel
déjà existant (non reproductible mais toujours un tirage valide) -> 5
points de mesure par combinaison (modèle, canaux, eval_on) pour une moyenne
± écart-type

Checkpoints dans `results/runs_seed{43,44,45,46}/`, jamais mélangés avec les
checkpoints officiels (`results/runs/`) ni entre seeds

Produit `results/multi_seed_grid.csv` (une ligne par modèle x canaux x seed x
eval_on), écrit de façon INCRÉMENTALE (une ligne ajoutée dès qu'elle est
calculée, pas tout à la fin), 84 entraînements au total (3x7x4), potentiellement
très très long (TinySleepNet/Mamba sont lents, Mamba nécessite WSL2 et a déjà
montré de l'instabilité numérique ponctuelle, voir scripts/13_train_mamba_sleep.py),
ce script DOIT pouvoir être interrompu et relancé sans perdre le travail déjà
fait (skip au niveau de la ligne, pas seulement du checkpoint)

Mamba nécessite `mamba_ssm` (Linux/WSL2 uniquement): Si absent (par exemple si lancé
depuis Windows), ce script saute Mamba avec un message clair, les 6 autres
modèles restent couverts.

Usage (depuis la racine du projet, avec le venv actif):
    python scripts/14_multi_seed_grid.py
    python scripts/14_multi_seed_grid.py --seeds 43 --models tinysleepnet --channels eeg_eog  # test ciblé
"""

import argparse
import importlib
import sys
from pathlib import Path

import pandas as pd
import torch

sys.stdout.reconfigure(encoding="utf-8")

sys.path.insert(0, str(Path(__file__).resolve().parent))
import run_experiment  # noqa: E402

# Modules numérotés -> importlib.import_module() (voir scripts/09_sc_plus_st_experiment.py
# pour le même patron et son explication)
tsn = importlib.import_module("12_train_tinysleepnet")
mamba_script = importlib.import_module("13_train_mamba_sleep")

REPO_ROOT = Path(__file__).resolve().parents[1]
RESULTS_DIR = REPO_ROOT / "results"
OUT_PATH = RESULTS_DIR / "multi_seed_grid.csv"

MODEL_ORDER = ["classical_lr", "classical_rf", "xgboost", "cnn1d", "attnsleep", "tinysleepnet", "mamba"]
CHANNEL_ORDER = ["eeg_only", "eog_only", "eeg_eog"]
EVAL_SETS = ["sc", "st_placebo", "st_temazepam"]
SEEDS = [43, 44, 45, 46]
METRIC_COLUMNS = ["macro_f1", "rem_precision", "rem_recall", "rem_f1", "kappa", "accuracy"]


def mamba_available() -> bool:
    """
    mamba_ssm (Linux/WSL2 uniquement, voir scripts/13_train_mamba_sleep.py)
    """
    try:
        import mamba_ssm  # noqa: F401

        return True
    except ImportError:
        return False


def runs_dir_for(seed: int) -> Path:
    return RESULTS_DIR / f"runs_seed{seed}"


def load_existing() -> pd.DataFrame | None:
    """
    Relu à chaque combo (pas une seule fois en mémoire) pour un resume sûr
    meme si une exécution précédente a été interrompue en plein milieu d'un combo
    """
    if OUT_PATH.exists():
        return pd.read_csv(OUT_PATH)
    return None


def row_exists(existing: pd.DataFrame | None, model: str, channels: str, seed: int, eval_on: str) -> bool:
    if existing is None or len(existing) == 0:
        return False
    mask = (
        (existing["model"] == model)
        & (existing["channels"] == channels)
        & (existing["seed"] == seed)
        & (existing["eval_on"] == eval_on)
    )
    return bool(mask.any())


def append_row(row: dict) -> None:
    """
    Écriture incrémentale: Une ligne ajoutée dès qu'elle est calculée (voir
    docstring du module, essentiel pour ne rien perdre sur une campagne aussi
    longue, contrairement à la plupart des autres scripts d'analyse qui
    écrivent tout le CSV en une seule fois à la toute fin)
    """
    pd.DataFrame([row]).to_csv(OUT_PATH, mode="a", header=not OUT_PATH.exists(), index=False)


def run_combo(model_name: str, channels: str, seed: int, device: str) -> None:
    runs_dir = runs_dir_for(seed)

    if model_name == "tinysleepnet":
        model = tsn.train_tinysleepnet(channels, device, force=False, runs_dir=runs_dir, seed=seed)
        evaluate = lambda eval_on: tsn.evaluate_tinysleepnet(model, channels, eval_on, device)  # noqa: E731
    elif model_name == "mamba":
        model = mamba_script.train_mamba(channels, device, force=False, runs_dir=runs_dir, seed=seed)
        evaluate = lambda eval_on: mamba_script.evaluate_mamba(model, channels, eval_on, device)  # noqa: E731
    else:
        estimator, family, _ = run_experiment.train_or_load_model(
            model_name, channels, "sc", device, force=False, runs_dir=runs_dir, seed=seed
        )
        evaluate = lambda eval_on: run_experiment.evaluate(estimator, family, channels, eval_on, device)  # noqa: E731

    for eval_on in EVAL_SETS:
        existing = load_existing()
        if row_exists(existing, model_name, channels, seed, eval_on):
            continue
        metrics = evaluate(eval_on)
        row = {
            "model": model_name, "channels": channels, "seed": seed, "eval_on": eval_on,
            **{c: metrics[c] for c in METRIC_COLUMNS},
        }
        append_row(row)
        print(f"  [{model_name}/{channels}/seed={seed}/{eval_on}] macro_f1={metrics['macro_f1']:.4f} kappa={metrics['kappa']:.4f}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seeds", default=",".join(map(str, SEEDS)), help="Seeds additionnels à tester, séparés par des virgules")
    parser.add_argument("--models", default=",".join(MODEL_ORDER), help="Modèles à tester, séparés par des virgules")
    parser.add_argument("--channels", default=",".join(CHANNEL_ORDER), help="Configs de canaux à tester, séparées par des virgules")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()

    seeds = [int(s) for s in args.seeds.split(",")]
    models = args.models.split(",")
    channels_list = args.channels.split(",")
    print(f"Device : {args.device} | seeds={seeds} | models={models} | channels={channels_list}")

    for seed in seeds:
        for channels in channels_list:
            for model_name in models:
                if model_name == "mamba" and not mamba_available():
                    print(f"\n=== mamba / {channels} / seed={seed} === SAUTÉ (mamba_ssm non installé - relancer depuis WSL2)")
                    continue

                existing = load_existing()
                if all(row_exists(existing, model_name, channels, seed, e) for e in EVAL_SETS):
                    print(f"=== {model_name} / {channels} / seed={seed} === déjà complet, sauté")
                    continue

                print(f"\n=== {model_name} / {channels} / seed={seed} ===")
                run_combo(model_name, channels, seed, args.device)

    print(f"\nTerminé (pour cette sélection). Résultats cumulés dans {OUT_PATH}")


if __name__ == "__main__":
    main()
