"""Standardisation des signaux par canal (moyenne/écart-type), ajoutée le 2026-11-19
suite au point 1 de la review de code de Mathieu

Décision d'équipe (confirmée par Mathieu): Les statistiques (moyenne, écart-type)
sont calculées UNE SEULE FOIS sur **SC-train uniquement**, puis réutilisées telles
quelles pour normaliser SC-val, SC-test, ET tout ST (placebo/temazepam), jamais
recalculées sur ces autres splits.
Ça évite toute fuite de données (le modèle ne "voit" jamais, même indirectement via la normalisation,
les statistiques de son propre jeu de validation/test) et assure qu'un même signal physique est toujours
transformé de la même façon peu importe dans quelle composition il apparaît

Les statistiques sont calculées sur les 3 canaux complets (EEG Fpz-Cz, EEG Pz-Oz,
EOG horizontal, dans cet ordre, voir CHANNEL_NAMES dans config.py) puisque le cache
(data/processed/*.npz) les stocke toujours tous les 3;
le découpage à une configuration de canaux donnée (eeg_only/eog_only/eeg_eog) se fait séparément, voir
composition.py::load_epochs_for_records()

Calculées une fois par scripts/preprocess.py et sauvegardées dans
data/metadata/channel_stats.json (petit fichier JSON, versionné dans git comme
recordings.parquet, c'est juste 2x3 nombres, aucune information sensible/propre à
une machine)
"""

import json
from pathlib import Path

import numpy as np


def compute_channel_stats(signals: np.ndarray) -> dict:
    """Calcule la moyenne et l'écart-type de chaque canal sur TOUTES les époques et
    TOUS les points temporels à la fois (axes 0 et 2 de `signals`)

    `signals`: (n_époques, n_canaux, 3000), typiquement les 3 canaux complets de
    toutes les nuits SC-train (voir scripts/preprocess.py)

    Retourne un dict simple (listes Python, pas des tableaux numpy) pour pouvoir le
    sérialiser directement en JSON sans conversion supplémentaire:
        {"mean": [m_eeg1, m_eeg2, m_eog], "std": [s_eeg1, s_eeg2, s_eog]}
    """
    mean = signals.mean(axis=(0, 2))
    std = signals.std(axis=(0, 2))
    return {"mean": mean.tolist(), "std": std.tolist()}


def save_channel_stats(stats: dict, path: Path) -> None:
    """Sauvegarde `stats` (voir compute_channel_stats) dans un fichier JSON lisible
    (indent=2), créé le dossier parent si besoin"""
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(stats, f, indent=2)


def load_channel_stats(path: Path) -> dict:
    """Relit un fichier de statistiques sauvegardé par save_channel_stats().

    Erreur explicite plutôt qu'un FileNotFoundError générique si le fichier
    n'existe pas encore, situation attendue tant que scripts/preprocess.py n'a pas
    encore été exécuté avec cette étape de calcul des statistiques
    """
    if not path.exists():
        raise FileNotFoundError(f"{path} introuvable - lancer scripts/preprocess.py d'abord.")
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def normalize_signals(signals: np.ndarray, stats: dict, channel_indices: list[int]) -> np.ndarray:
    """Applique `(x - moyenne) / écart-type` à `signals`, canal par canal.

    `signals`: (n_époques, n_canaux_DÉJÀ_découpés, 3000), c-à-d que `signals` a
    déjà été réduit aux canaux demandés (voir load_epochs_for_records()), alors que
    `stats` contient les statistiques des 3 canaux COMPLETS. `channel_indices` (les
    mêmes indices que ceux utilisés pour découper `signals`, voir CHANNEL_CONFIGS
    dans config.py) sert donc à sélectionner, dans `stats`, les bonnes
    moyennes/écarts-types correspondant aux canaux effectivement présents dans
    `signals`, et dans le même ordre

    Note: This function modifies the input array in place.
    The input must be a writable floating-point NumPy array.
    """

    # Keep normalization statistics in the same dtype as the input signals.
    mean = np.asarray(
        stats["mean"], dtype=signals.dtype
    )[channel_indices].reshape(1, -1, 1)

    std = np.asarray(
        stats["std"], dtype=signals.dtype
    )[channel_indices].reshape(1, -1, 1)

    # Normalize in place to avoid allocating large intermediate arrays.
    np.subtract(signals, mean, out=signals)
    np.divide(signals, std, out=signals)

    return signals
