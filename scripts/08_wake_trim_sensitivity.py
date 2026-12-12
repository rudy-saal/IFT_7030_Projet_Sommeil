"""Analyse de sensibilité du trim de Wake

`WAKE_BUFFER_MIN = 30` (30 minutes, voir src/sleep_rem/config.py) est le choix
retenu depuis le Jalon 1 pour couper l'excès d'époques de Wake en début/fin de
nuit (voir trim_wake_buffer() dans edf_loader.py et doc/ARCHITECTURE.md).
On n'a jamais vraiment vérifié si 30 min est une décision robuste ou arbitraire.
Ce script ré-entraîne sur 2 variantes qui encadrent ce défaut (15 minutes et 60 minutes) et
compare à la ligne déjà officielle (30 min) de results/comparison_table.csv.

Portée (décidée en équipe): Les 7 modèles du projet, avec canal `eeg_eog` seulement
(pas les 3 configs de canaux, pour limiter le coût GPU).
TinySleepNet/Mamba, ajoutés après cette décision initiale, ont été inclus par la suite (toujours dans
le même esprit: limiter le cout GPU au strict nécessaire pour répondre à la question posée, pas une grille complète).
ST est hors scope: On n'évalue que sur SC-test (car la question posée est
"est-ce que le trim change nos résultats", pas "est-ce que ça change la généralisation").

TinySleepNet et Mamba ont un contrat `forward()` différent des 5 autres modèles
(voir leurs modules respectifs) et ne passent donc PAS par
`run_experiment.train_or_load_model()`/`evaluate()`, ils réutilisent les
fonctions dédiées de scripts/12_train_tinysleepnet.py/scripts/13_train_mamba_sleep.py
(généralisées pour accepter `cache_dir` en plus de
`train_on`/`runs_dir`/`channel_stats_path`/`recordings_df`, voir
`run_training_and_eval_tinysleepnet()`/`run_training_and_eval_mamba()` plus bas)

Mamba nécessite `mamba_ssm` (Linux/WSL2 uniquement, voir le docstring de
scripts/13_train_mamba_sleep.py) : si absent (ex. lancé depuis Windows), ce
script saute Mamba avec un message clair, les 6 autres modèles restent couverts.

Pour chaque buffer_min dans {15, 60}, voici les étapes suivies:
  1. On construit une cache ALTERNATIF de toutes les nuits SC
     (data/processed_wake{buffer_min}/<record_id>.npz), en ré-important
     load_raw_and_annotations/segment_epochs/trim_wake_buffer directement
     plutôt que build_record_arrays() (qui a `buffer_min` figé en dur), voir
     edf_loader.py.
     Idempotence: Une nuit déjà en cache n'est pas reparsée.

  2. On calcule channel_stats_wake{buffer_min}.json sur SC-train (de CE cache
     alternatif), en réutilisant directement
     scripts/preprocess.py::compute_and_save_channel_stats().

  3. Pour chacun des 5 modèles: On entraîne (ou charge un checkpoint déjà
     présent dans results/runs_wake{buffer_min}/, un dossier dédié pour ne
     jamais mélanger avec les checkpoints officiels à 30 min) via
     run_experiment.train_or_load_model(..., cache_dir=..., channel_stats_path=...),
     puis évalue sur SC-test via run_experiment.evaluate(...).

Produit `results/wake_trim_sensitivity.csv` (une ligne par modèle x
buffer_min, incluant la ligne buffer_min=30 recopiée depuis
comparison_table.csv, pas besoin de la ré-entraîner ici).

Utilisation (depuis la racine du projet, avec le venv actif) :
    python scripts/08_wake_trim_sensitivity.py
    python scripts/08_wake_trim_sensitivity.py --buffer-mins 15 --models classical_lr  # test ciblé
"""

import argparse
import importlib
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from tqdm import tqdm

sys.stdout.reconfigure(encoding="utf-8")

sys.path.insert(0, str(Path(__file__).resolve().parent))
import preprocess
import run_experiment

from sleep_rem.data.composition import load_recordings_index  # noqa: E402
from sleep_rem.data.edf_loader import load_raw_and_annotations, segment_epochs, trim_wake_buffer  # noqa: E402

# Modules numérotés -> importlib.import_module() (voir scripts/09_sc_plus_st_experiment.py
# pour le même patron et son explication)
tsn = importlib.import_module("12_train_tinysleepnet")
mamba_script = importlib.import_module("13_train_mamba_sleep")

REPO_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = REPO_ROOT / "data"
RESULTS_DIR = REPO_ROOT / "results"
COMPARISON_TABLE_PATH = RESULTS_DIR / "comparison_table.csv"
OUT_PATH = RESULTS_DIR / "wake_trim_sensitivity.csv"

CHANNELS = "eeg_eog"
BASELINE_BUFFER_MIN = 30
MODEL_ORDER = ["classical_lr", "classical_rf", "xgboost", "cnn1d", "attnsleep", "tinysleepnet", "mamba"]


def mamba_available() -> bool:
    """
    mamba_ssm (Linux/WSL2 uniquement, voir scripts/13_train_mamba_sleep.py)
    """
    try:
        import mamba_ssm  # noqa: F401

        return True
    except ImportError:
        return False

METRIC_COLUMNS = ["macro_f1", "rem_precision", "rem_recall", "rem_f1", "kappa", "accuracy"]


def cache_dir_for(buffer_min: int) -> Path:
    return DATA_DIR / "processed" if buffer_min == BASELINE_BUFFER_MIN else DATA_DIR / f"processed_wake{buffer_min}"


def channel_stats_path_for(buffer_min: int) -> Path:
    return DATA_DIR / "metadata" / f"channel_stats_wake{buffer_min}.json"


def runs_dir_for(buffer_min: int) -> Path:
    return RESULTS_DIR / f"runs_wake{buffer_min}"


def build_alt_cache(buffer_min: int, sc_rows: pd.DataFrame, cache_dir: Path, force: bool = False) -> None:
    """
    Meme logique que preprocess.py::cache_all_records(), mais limitée aux nuits
    SC et avec un buffer_min personnalisé (pas celui qui est figé dans build_record_arrays())
    """
    cache_dir.mkdir(parents=True, exist_ok=True)

    n_epochs_total, n_rem_total = 0, 0
    for _, row in tqdm(sc_rows.iterrows(), total=len(sc_rows), desc=f"Cache SC (buffer={buffer_min}min)"):
        out_path = cache_dir / f"{row['record_id']}.npz"

        if out_path.exists() and not force:
            labels_bin = np.load(out_path)["labels_bin"]
        else:
            raw = load_raw_and_annotations(row["psg_path"], row["hyp_path"])
            epochs = segment_epochs(raw)
            epochs = trim_wake_buffer(epochs, buffer_min=buffer_min)
            np.savez_compressed(
                out_path,
                signals=epochs["signals"].astype(np.float32),
                labels_bin=epochs["labels_bin"],
                stage_labels=epochs["stage_labels"],
                onsets_sec=epochs["onsets_sec"],
                sfreq=raw.info["sfreq"],
            )
            labels_bin = epochs["labels_bin"]

        n_epochs_total += len(labels_bin)
        n_rem_total += int(labels_bin.sum())

    print(f"  -> {n_epochs_total} époques SC, fraction REM = {n_rem_total / n_epochs_total:.1%}")


def build_alt_channel_stats(recordings: pd.DataFrame, cache_dir: Path, out_path: Path, force: bool = False) -> None:
    if out_path.exists() and not force:
        print(f"  -> {out_path} déjà présent, calcul sauté (--force-cache pour recalculer).")
        return
    preprocess.compute_and_save_channel_stats(recordings, cache_dir, out_path)


def run_training_and_eval(model_name: str, device: str, cache_dir: Path, channel_stats_path: Path, runs_dir: Path, force_train: bool) -> dict:
    estimator, family, _ = run_experiment.train_or_load_model(
        model_name, CHANNELS, "sc", device, force=force_train,
        runs_dir=runs_dir, cache_dir=cache_dir, channel_stats_path=channel_stats_path,
    )
    metrics = run_experiment.evaluate(
        estimator, family, CHANNELS, "sc", device,
        cache_dir=cache_dir, channel_stats_path=channel_stats_path,
    )
    return metrics


def run_training_and_eval_tinysleepnet(device: str, cache_dir: Path, channel_stats_path: Path, runs_dir: Path, force_train: bool) -> dict:
    model = tsn.train_tinysleepnet(
        CHANNELS, device, force=force_train, train_on="sc",
        runs_dir=runs_dir, cache_dir=cache_dir, channel_stats_path=channel_stats_path,
    )
    return tsn.evaluate_tinysleepnet(model, CHANNELS, "sc", device, cache_dir=cache_dir, channel_stats_path=channel_stats_path)


def run_training_and_eval_mamba(device: str, cache_dir: Path, channel_stats_path: Path, runs_dir: Path, force_train: bool) -> dict:
    model = mamba_script.train_mamba(
        CHANNELS, device, force=force_train, train_on="sc",
        runs_dir=runs_dir, cache_dir=cache_dir, channel_stats_path=channel_stats_path,
    )
    return mamba_script.evaluate_mamba(model, CHANNELS, "sc", device, cache_dir=cache_dir, channel_stats_path=channel_stats_path)


def load_baseline_rows(models: list[str]) -> list[dict]:
    """
    On recopie la ligne buffer_min=30 (déjà officielle de nos résultats initiaux) depuis comparison_table.csv,
    pas besoin de la re-training
    """
    table = pd.read_csv(COMPARISON_TABLE_PATH)
    baseline = table[(table["channels"] == CHANNELS) & (table["train_on"] == "sc") & (table["eval_on"] == "sc") & (table["model"].isin(models))]

    rows = []
    for _, row in baseline.iterrows():
        rows.append({"model": row["model"], "channels": CHANNELS, "buffer_min": BASELINE_BUFFER_MIN, **{col: row[col] for col in METRIC_COLUMNS}})
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--buffer-mins", default="15,60", help="Durées de buffer à tester, séparées par des virgules (en minutes)")
    parser.add_argument("--models", default=",".join(MODEL_ORDER), help="Modèles à tester, séparés par des virgules")
    parser.add_argument("--force-cache", action="store_true", help="Reconstruit le cache alternatif + les stats même s'ils existent déjà")
    parser.add_argument("--force-train", action="store_true", help="Réentraîne même si un checkpoint existe déjà pour (modèle, buffer_min)")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()

    buffer_mins = [int(b) for b in args.buffer_mins.split(",")]
    models = args.models.split(",")
    print(f"Device : {args.device} | buffer_mins={buffer_mins} | models={models}")

    recordings = load_recordings_index()
    sc_rows = recordings[recordings["dataset"] == "SC"]

    results = []
    for buffer_min in buffer_mins:
        print(f"\n=== buffer_min = {buffer_min} min ===")
        cache_dir = cache_dir_for(buffer_min)
        channel_stats_path = channel_stats_path_for(buffer_min)
        runs_dir = runs_dir_for(buffer_min)

        build_alt_cache(buffer_min, sc_rows, cache_dir, force=args.force_cache)
        build_alt_channel_stats(recordings, cache_dir, channel_stats_path, force=args.force_cache)

        for model_name in models:
            if model_name == "mamba" and not mamba_available():
                print(f"\n--- mamba / buffer={buffer_min}min --- SAUTÉ (mamba_ssm non installé - relancer ce script depuis WSL2, voir scripts/13_train_mamba_sleep.py)")
                continue

            print(f"\n--- {model_name} / buffer={buffer_min}min ---")
            if model_name == "tinysleepnet":
                metrics = run_training_and_eval_tinysleepnet(args.device, cache_dir, channel_stats_path, runs_dir, args.force_train)
            elif model_name == "mamba":
                metrics = run_training_and_eval_mamba(args.device, cache_dir, channel_stats_path, runs_dir, args.force_train)
            else:
                metrics = run_training_and_eval(model_name, args.device, cache_dir, channel_stats_path, runs_dir, args.force_train)
            print(f"  macro_f1={metrics['macro_f1']:.4f}  kappa={metrics['kappa']:.4f}")
            results.append({"model": model_name, "channels": CHANNELS, "buffer_min": buffer_min, **{col: metrics[col] for col in METRIC_COLUMNS}})

    results.extend(load_baseline_rows(models))

    table = pd.DataFrame(results).sort_values(by=["model", "buffer_min"], ignore_index=True)
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(OUT_PATH, index=False)
    print(f"\nRésultats écrits dans {OUT_PATH}")
    print(table.to_string(index=False))


if __name__ == "__main__":
    main()