"""
Fait l'évaluation de nos 7 modèles officiels (entraînés sur SC, canal
eeg_eog) sur le dataset alternatif partiel DCSM, un dataset EXTERNE à Sleep-EDF
(centre clinique différent, montage différent, population clinique diverse plutôt que des sujets sains comme
SC/ST, voir src/sleep_rem/data/dcsm_loader.py pour tout le contexte)

Contrairement à ST (généralisation SC -> ST, même dataset PhysioNet), ce test
répond à une question plus dure:
"Est-ce que ça généralise à un dataset qu'on n'a JAMAIS vu auparavant, construit par une autre équipe,
avec un format et un montage différents?".

Nous ne faisons aucun réentraînement ici, seulement de l'inférence avec les
checkpoints officiels déjà entraînés sur SC (`results/runs/`)

Normalisation: On applique volontairement les statistiques OFFICIELLES
(calculées sur SC-train, `data/metadata/channel_stats.json`), jamais recalculées
sur DCSM, pour rester cohérent avec notre protocole déjà appliqué à ST (voir
composition.py: "TOUTE composition est normalisée avec les MÊMES statistiques").
C'est un test plus sévère (aucune recalibration au nouveau site), ce qui est
justement le but d'un vrai test de généralisation zero-shot

Prérequis: S'assurer d'avoir déjà téléchargé un sous-ensemble DCSM via
`scripts/10_fetch_dcsm_subset.py` (voir `data/raw_dcsm/`)

Produit `results/dcsm_generalization.csv`.

TinySleepNet et Mamba ont un contrat `forward()` différent des 5 autres
modèles (voir leurs modules respectifs) et ne passent donc PAS par
`run_experiment.train_or_load_model()`/`evaluate_on_dcsm()`, ils ont besoin
d'une liste de (signals, labels) PAR SUJET plutôt que d'un tableau plat
concaténé (voir `load_dcsm_records_list()`), réutilisent les fonctions
dédiées de scripts/12_train_tinysleepnet.py/scripts/13_train_mamba_sleep.py
pour charger le checkpoint officiel SC (aucun réentraînement) et faire
l'inférence.
Mamba nécessite `mamba_ssm` (Linux/WSL2 uniquement, voir le
docstring de scripts/13_train_mamba_sleep.py): Si absent (par exemple si lancé depuis
Windows), ce script saute Mamba avec un message clair, les 6 autres modèles
restent couverts

Utilisation (depuis la racine du projet, avec le venv actif):
    python scripts/11_evaluate_on_dcsm.py
"""

import importlib
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

sys.stdout.reconfigure(encoding="utf-8")

sys.path.insert(0, str(Path(__file__).resolve().parent))
import run_experiment  # noqa: E402

from sleep_rem.config import CHANNEL_CONFIGS  # noqa: E402
from sleep_rem.data.composition import DEFAULT_CHANNEL_STATS_PATH, SleepEpochsDataset  # noqa: E402
from sleep_rem.data.dcsm_loader import load_dcsm_record  # noqa: E402
from sleep_rem.data.normalization import load_channel_stats, normalize_signals  # noqa: E402
from sleep_rem.evaluation.metrics import compute_metrics  # noqa: E402

# Modules numérotés -> importlib.import_module() (voir scripts/09_sc_plus_st_experiment.py
# pour le même patron et son explication)
tsn = importlib.import_module("12_train_tinysleepnet")
mamba_script = importlib.import_module("13_train_mamba_sleep")

REPO_ROOT = Path(__file__).resolve().parents[1]
DCSM_RAW_DIR = REPO_ROOT / "data" / "raw_dcsm"
OUT_PATH = REPO_ROOT / "results" / "dcsm_generalization.csv"

CHANNELS = "eeg_eog"
MODEL_ORDER = ["classical_lr", "classical_rf", "xgboost", "cnn1d", "attnsleep", "tinysleepnet", "mamba"]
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


def load_dcsm_arrays() -> dict:
    """
    Charge et concatene tous les sujets DCSM déjà téléchargés dans
    `data/raw_dcsm/`, normalisés avec les statistiques SC-train officielles
    (voir la docstring du module)
    """
    subject_dirs = sorted(p for p in DCSM_RAW_DIR.iterdir() if p.is_dir())
    if not subject_dirs:
        raise FileNotFoundError(f"Aucun sujet trouvé dans {DCSM_RAW_DIR} - lancer scripts/10_fetch_dcsm_subset.py d'abord.")

    signals_per_subject = []
    labels_per_subject = []
    for subject_dir in subject_dirs:
        epochs = load_dcsm_record(subject_dir)
        signals_per_subject.append(epochs["signals"])
        labels_per_subject.append(epochs["labels_bin"])

    signals = np.concatenate(signals_per_subject, axis=0)
    labels = np.concatenate(labels_per_subject, axis=0)

    stats = load_channel_stats(DEFAULT_CHANNEL_STATS_PATH)
    channel_indices = CHANNEL_CONFIGS[CHANNELS]
    signals = normalize_signals(signals, stats, channel_indices)

    print(f"DCSM : {len(subject_dirs)} sujets, {len(labels)} époques, fraction REM = {labels.mean():.1%}")
    return {"signals": signals, "labels": labels, "n_subjects": len(subject_dirs)}


def load_dcsm_records_list() -> list[tuple[np.ndarray, np.ndarray]]:
    """
    Comme load_dcsm_arrays(), mais retourne une liste de (signals, labels) PAR
    SUJET (pas un tableau plat concaténé), le format attendu par les
    run_epoch() de scripts/12_train_tinysleepnet.py/scripts/13_train_mamba_sleep.py
    (regroupement par "nuit", DCSM n'a qu'une nuit par sujet).
    Chaque sujet est normalisé avec les STATS OFFICIELLES SC-train (même protocole zero-shot que
    load_dcsm_arrays(), voir la docstring du module)
    """
    subject_dirs = sorted(p for p in DCSM_RAW_DIR.iterdir() if p.is_dir())
    if not subject_dirs:
        raise FileNotFoundError(f"Aucun sujet trouvé dans {DCSM_RAW_DIR} - lancer scripts/10_fetch_dcsm_subset.py d'abord.")

    stats = load_channel_stats(DEFAULT_CHANNEL_STATS_PATH)
    channel_indices = CHANNEL_CONFIGS[CHANNELS]

    records = []
    for subject_dir in subject_dirs:
        epochs = load_dcsm_record(subject_dir)
        signals = normalize_signals(epochs["signals"], stats, channel_indices)
        records.append((signals, epochs["labels_bin"]))
    return records


def evaluate_tinysleepnet_on_dcsm(device: str, records: list[tuple[np.ndarray, np.ndarray]]) -> dict:
    """
    Charge le checkpoint officiel SC (aucun réentraînement) et l'évalue sur DCSM
    """
    model = tsn.train_tinysleepnet(CHANNELS, device, force=False)
    config = tsn.load_config()
    in_channels = len(CHANNEL_CONFIGS[CHANNELS])
    return tsn.run_epoch(
        model, records, device, config["batch_size"], config["seq_length"], in_channels,
        class_weights=None, l2_weight_decay=0.0, clip_grad_norm=0.0, optimizer=None,
    )


def evaluate_mamba_on_dcsm(device: str, records: list[tuple[np.ndarray, np.ndarray]]) -> dict:
    """
    Charge le checkpoint officiel SC (aucun réentraînement) et l'évalue sur DCSM
    """
    model = mamba_script.train_mamba(CHANNELS, device, force=False)
    return mamba_script.run_epoch(model, records, device, class_weights=None, clip_grad_norm=0.0, optimizer=None)


def evaluate_on_dcsm(estimator, family: str, device: str, arrays: dict) -> dict:
    """
    Meme logique de prédiction que run_experiment.py::evaluate(), mais sur les
    tableaux DCSM déjà chargés en mémoire plutôt que via get_split_dataset() (qui
    ne connaît que les compositions Sleep-EDF SC/ST, et pas DCSM)
    """
    if family == "torch":
        dataset = SleepEpochsDataset(arrays["signals"], arrays["labels"])
        loader = DataLoader(dataset, batch_size=128, shuffle=False)
        y_true, y_pred = run_experiment.predict_torch_on_loader(estimator, loader, device)
    elif family == "classical":
        from sleep_rem.features.classical_features import build_feature_matrix

        X_eval = build_feature_matrix(arrays["signals"])
        y_true = arrays["labels"]
        y_pred = estimator.predict(X_eval)
    else:
        raise ValueError(f"family inconnue : '{family}'")

    return compute_metrics(y_true, y_pred)


def main() -> None:
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Device : {device}")

    arrays = load_dcsm_arrays()
    dcsm_records = None  # construit à la demande seulement (tinysleepnet/mamba), voir plus bas

    results = []
    for model_name in MODEL_ORDER:
        if model_name == "mamba" and not mamba_available():
            print("\n=== mamba === SAUTÉ (mamba_ssm non installé - relancer ce script depuis WSL2, voir scripts/13_train_mamba_sleep.py)")
            continue

        print(f"\n=== {model_name} ===")
        if model_name in ("tinysleepnet", "mamba"):
            if dcsm_records is None:
                dcsm_records = load_dcsm_records_list()
            metrics = evaluate_tinysleepnet_on_dcsm(device, dcsm_records) if model_name == "tinysleepnet" else evaluate_mamba_on_dcsm(device, dcsm_records)
        else:
            estimator, family, _ = run_experiment.train_or_load_model(model_name, CHANNELS, "sc", device, force=False)
            metrics = evaluate_on_dcsm(estimator, family, device, arrays)

        print(f"  macro_f1={metrics['macro_f1']:.4f}  kappa={metrics['kappa']:.4f}  rem_recall={metrics['rem_recall']:.4f}")
        results.append({
            "model": model_name, "channels": CHANNELS, "train_on": "sc", "eval_on": "dcsm",
            "n_subjects": arrays["n_subjects"],
            **{c: metrics[c] for c in METRIC_COLUMNS},
        })

    table = pd.DataFrame(results).sort_values(by="model", ignore_index=True)
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(OUT_PATH, index=False)
    print(f"\nRésultats écrits dans {OUT_PATH}")
    print(table.to_string(index=False))


if __name__ == "__main__":
    main()
