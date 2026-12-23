"""Investigation (PAS une nouvelle analyse officielle du rapport): Pourquoi
TinySleepNet et Mamba, les deux modèles qui modélisent une dépendance
temporelle entre époques, s'effondrent sur DCSM (section 9 du rapport,
macro-F1 ~0.51/0.52) alors que CNN1D (indépendant, aucune mémoire
inter-époques) y excelle (0.767) ?

Hypothèse testée: Les modèles temporels ont appris, sur Sleep-EDF (sujets
sains, protocole de laboratoire), une structure de TIMING du REM au cours de
la nuit (ex. premier épisode REM ~70-100 min après l'endormissement, cycles
réguliers ~90 min) qui ne se transfère pas à DCSM (population clinique
diverse référée pour un trouble du sommeil - timing du REM potentiellement
très différent, ex. latence REM anormalement courte dans certains troubles).
Si vrai, le rappel REM des modèles temporels devrait être particulièrement
faible sur les époques REM qui surviennent à un moment "atypique" par rapport
à la distribution SC.

Ne réentraîne RIEN: Réutilise les checkpoints officiels SC déjà entraînés
(aucun côté WSL2/Mamba nécessaire si on se limite à tinysleepnet/cnn1d, mais
mamba est inclus par souci de complétude, lancé automatiquement si disponible).

Usage (depuis la racine du projet, avec le venv actif) :
    python scripts/16_investigate_dcsm_failure.py
"""

import importlib
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

sys.stdout.reconfigure(encoding="utf-8")

sys.path.insert(0, str(Path(__file__).resolve().parent))
import run_experiment  # noqa: E402
dcsm_script = importlib.import_module("11_evaluate_on_dcsm")
tsn = importlib.import_module("12_train_tinysleepnet")
mamba_script = importlib.import_module("13_train_mamba_sleep")

from sleep_rem.data.composition import get_split_arrays  # noqa: E402

REPO_ROOT = Path(__file__).resolve().parents[1]
CHANNELS = "eeg_eog"
EPOCH_MIN = 0.5  # 30s = 0.5 min


def mamba_available() -> bool:
    try:
        import mamba_ssm  # noqa: F401

        return True
    except ImportError:
        return False


def rem_onset_minutes(records: list[tuple[np.ndarray, np.ndarray]]) -> list[float]:
    """
    Pour chaque nuit, retourne le temps (en minutes depuis le DÉBUT de la nuit
    APRÈS trim de Wake) du PREMIER épisode REM - une approximation simple et
    robuste de la "latence REM", sans avoir besoin de détecter des cycles
    complets.
    """
    onsets = []
    for _, labels in records:
        rem_indices = np.where(labels == 1)[0]
        if len(rem_indices) > 0:
            onsets.append(rem_indices[0] * EPOCH_MIN)
    return onsets


def rem_epoch_positions(records: list[tuple[np.ndarray, np.ndarray]]) -> list[float]:
    """Position (en minutes depuis le début de la nuit) de CHAQUE époque REM
    (pas seulement la première), toutes nuits confondues."""
    positions = []
    for _, labels in records:
        rem_indices = np.where(labels == 1)[0]
        positions.extend((rem_indices * EPOCH_MIN).tolist())
    return positions


def predict_per_record(model_name: str, records: list[tuple[np.ndarray, np.ndarray]], device: str):
    """
    Retourne une liste de (y_true, y_pred) PAR NUIT/SUJET (dans le même ordre
    que `records`), peu importe le modèle, dispatch sur le contrat forward()
    propre à chaque famille (voir les 3 branches ci-dessous, même logique que
    scripts/11_evaluate_on_dcsm.py et les scripts dédiés 12/13, mais ici
    on garde les prédictions PAR NUIT au lieu de ne garder que les métriques
    agrégées, pour pouvoir croiser avec le timing).
    """
    if model_name == "tinysleepnet":
        model = tsn.train_tinysleepnet(CHANNELS, device, force=False)
        model.eval()
        results = []
        # Pas de découpage en chunks ici (contrairement à l'entraînement, voir
        # iterate_batch_multiple_seq()) : en évaluation (pas de rétropropagation
        # à tronquer), le LSTM se déroule sur TOUTE la nuit en un seul appel,
        # avec un état remis à zéro au début de chaque nuit (même principe que
        # start_loop dans run_epoch(), simplifié ici car batch_size=1 nuit à la fois).
        with torch.no_grad():
            for signals, labels in records:
                state = model.zero_state(1, device)
                x = torch.from_numpy(signals).unsqueeze(0).to(device)
                logits, _ = model(x, state)
                y_pred = logits.argmax(dim=-1).squeeze(0).cpu().numpy()
                results.append((labels, y_pred))
        return results

    if model_name == "mamba":
        model = mamba_script.train_mamba(CHANNELS, device, force=False)
        model.eval()
        results = []
        with torch.no_grad():
            for signals, labels in records:
                x = torch.from_numpy(signals).float().to(device)
                logits = model(x)
                y_pred = logits.argmax(dim=-1).cpu().numpy()
                results.append((labels, y_pred))
        return results

    # cnn1d (famille "torch" générique, run_experiment.py)
    estimator, family, _ = run_experiment.train_or_load_model(model_name, CHANNELS, "sc", device, force=False)
    estimator.eval()
    results = []
    with torch.no_grad():
        for signals, labels in records:
            x = torch.from_numpy(signals).float().to(device)
            logits = estimator(x)
            y_pred = logits.argmax(dim=-1).cpu().numpy()
            results.append((labels, y_pred))
    return results


def main() -> None:
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Device : {device}")

    print("\n=== Distribution du timing REM : SC (entraînement) vs DCSM ===")
    sc_train_arrays = get_split_arrays("sc", "train", CHANNELS)
    sc_records = tsn.group_by_record(sc_train_arrays)
    sc_onsets = rem_onset_minutes(sc_records)
    sc_positions = rem_epoch_positions(sc_records)

    dcsm_records = dcsm_script.load_dcsm_records_list()
    dcsm_onsets = rem_onset_minutes(dcsm_records)
    dcsm_positions = rem_epoch_positions(dcsm_records)

    print(f"SC-train   : latence REM (1er épisode) - médiane={np.median(sc_onsets):.1f} min, moyenne={np.mean(sc_onsets):.1f} min, [{np.min(sc_onsets):.1f}, {np.max(sc_onsets):.1f}]")
    print(f"DCSM       : latence REM (1er épisode) - médiane={np.median(dcsm_onsets):.1f} min, moyenne={np.mean(dcsm_onsets):.1f} min, [{np.min(dcsm_onsets):.1f}, {np.max(dcsm_onsets):.1f}]")
    print(f"SC-train   : position de CHAQUE époque REM - médiane={np.median(sc_positions):.1f} min (n={len(sc_positions)})")
    print(f"DCSM       : position de CHAQUE époque REM - médiane={np.median(dcsm_positions):.1f} min (n={len(dcsm_positions)})")

    models = ["cnn1d", "tinysleepnet"]
    if mamba_available():
        models.append("mamba")
    else:
        print("\n(mamba sauté - mamba_ssm non installé, relancer depuis WSL2 pour l'inclure)")

    print("\n=== Prédictions par modèle sur DCSM ===")
    per_model_results = {}
    for model_name in models:
        print(f"\n--- {model_name} ---")
        results = predict_per_record(model_name, dcsm_records, device)
        per_model_results[model_name] = results

        all_true = np.concatenate([t for t, _ in results])
        all_pred = np.concatenate([p for _, p in results])
        tp = int(((all_true == 1) & (all_pred == 1)).sum())
        fn = int(((all_true == 1) & (all_pred == 0)).sum())
        fp = int(((all_true == 0) & (all_pred == 1)).sum())
        tn = int(((all_true == 0) & (all_pred == 0)).sum())
        print(f"  Matrice de confusion : TP={tp} FN={fn} FP={fp} TN={tn}")
        print(f"  Rappel REM = {tp / (tp + fn):.3f}")

    # Croisement timing x succès/échec, pour les modèles temporels vs CNN1D
    print("\n=== Position (minutes dans la nuit) des époques REM manquées vs détectées ===")
    for model_name in models:
        results = per_model_results[model_name]
        missed_positions, caught_positions = [], []
        for labels, preds in results:
            rem_idx = np.where(labels == 1)[0]
            for idx in rem_idx:
                pos = idx * EPOCH_MIN
                if preds[idx] == 1:
                    caught_positions.append(pos)
                else:
                    missed_positions.append(pos)
        print(f"\n--- {model_name} ---")
        if caught_positions:
            print(f"  REM DÉTECTÉES ({len(caught_positions)}) : médiane position = {np.median(caught_positions):.1f} min")
        if missed_positions:
            print(f"  REM MANQUÉES  ({len(missed_positions)}) : médiane position = {np.median(missed_positions):.1f} min")

    # Sauvegarde brute pour analyse/figure ultérieure si besoin
    out_path = REPO_ROOT / "results" / "dcsm_failure_investigation.csv"
    rows = []
    for model_name in models:
        for labels, preds in per_model_results[model_name]:
            rem_idx = np.where(labels == 1)[0]
            for idx in rem_idx:
                rows.append({"model": model_name, "position_min": idx * EPOCH_MIN, "detected": bool(preds[idx] == 1)})
    pd.DataFrame(rows).to_csv(out_path, index=False)
    print(f"\nDonnées brutes (position x détection) écrites dans {out_path}")


if __name__ == "__main__":
    main()
