"""
Ceci est un Loader pour le dataset EXTERNE DCSM (Danish Center for Sleep Medicine) qui nous a été suggéré par le MASS,
utilisé UNIQUEMENT pour un test de généralisation hors Sleep-EDF (Jalon 4, Tests Bonus), jamais
pour entraîner.
Contrairement à ST (même dataset PhysioNet, même format EDF que SC), DCSM vient d'un centre clinique différent, avec:
  - un format de fichier différent (HDF5 + annotations texte "onset,duration,stade", pas EDF+ comme Sleep-EDF);
  - un montage d'électrodes clinique différent (référence mastoïde controlatérale,
    exemple: "F4-M1", pas de dérivation "Fpz-Cz"/"Pz-Oz" équivalente exacte);
  - une fréquence d'échantillonnage différente (256 Hz, pas 100 Hz);
  - une population clinique diverse (patients visitant le DCSM pour un trouble du
    sommeil non spécifié), pas des sujets sains comme SC.

Source: Perslev et al., "U-Sleep: Resilient High-Frequency Sleep Staging" (2021)

Accès : https://erda.ku.dk/public/archives/db553715ecbe1f3ac66c1dc569826eef/
(255 sujets, 365 Go au total en un seul zip, voir scripts/10_fetch_dcsm_subset.py pour
le téléchargement sélectif d'un sous-ensemble via le serveur de fichiers individuel
utilisé par le paquet `psg_utils` des auteurs, sans dépendre de ce paquet)

Correspondance de canaux (approximative, documentée explicitement, PAS une
correspondance électrode-à-électrode): On choisit les 2 canaux EEG et le canal EOG
les plus proches en position de notre montage Sleep-EDF (frontal+occipital pour
l'EEG, un œil pour l'EOG), dans le MÊME ORDRE que `CHANNEL_NAMES` (config.py), pour
que `CHANNEL_CONFIGS`/la normalisation existante s'appliquent sans changement:
  - EEG Fpz-Cz (frontal)   -> F4-M1
  - EEG Pz-Oz (occipital)  -> O2-M1
  - EOG horizontal         -> E1-M2
"""

from pathlib import Path

import h5py
import numpy as np
from scipy.signal import resample_poly

from sleep_rem.config import EPOCH_LEN, EPOCH_SEC, FS_HZ, STAGE_TO_BINARY, WAKE_BUFFER_MIN
from sleep_rem.data.edf_loader import trim_wake_buffer

DCSM_CHANNEL_NAMES = ["F4-M1", "O2-M1", "E1-M2"]

# Les valeurs brutes stockées dans psg.h5 sont en MICROVOLTS (confirmé
# empiriquement: écart-type ~100-120 sur un sujet exploratoire, cohérent avec
# une amplitude EEG en µV, et PAS en volts).
# `mne` (utilisé par edf_loader.py pour Sleep-EDF) retourne systématiquement ses signaux en VOLTS,
# nos statistiques de normalisation officielles (data/metadata/channel_stats.json) ont un écart-type
# de l'ordre de 1e-5, cohérent avec des volts, et PAS des microvolts.
# Sans cette conversion, chaque valeur normalisée serait ~1 000 000x trop grande, ce qui a
# été confirmé empiriquement (tous les modèles s'effondraient vers un
# comportement dégénéré, toujours/jamais REM, avant ce petit correctif).
MICROVOLTS_TO_VOLTS = 1e-6

# DCSM étiquette chaque bloc "W"/"N1"/"N2"/"N3"/"REM" (fichier hypnogram.ids), pas
# "Sleep stage W"/"Sleep stage R" comme Sleep-EDF.
# On traduit ici vers les chaînes EXACTES de Sleep-EDF pour pouvoir réutiliser STAGE_TO_BINARY et trim_wake_buffer()
# que nous avons déjà dans edf_loader.py SANS LES MODIFIER.
DCSM_STAGE_TO_SLEEP_EDF_LABEL = {
    "W": "Sleep stage W",
    "N1": "Sleep stage 1",
    "N2": "Sleep stage 2",
    "N3": "Sleep stage 3",
    "REM": "Sleep stage R",
}


def parse_hypnogram_ids(path: Path) -> list[tuple[float, float, str]]:
    """
    Lit un fichier `hypnogram.ids` (format "onset_sec,duration_sec,stade", un
    bloc par ligne, voir exemple réel inspecté dans data/dcsm_probe/)

    Retourne la liste de tuples (onset, duration, stade) bruts, un par ligne
    """
    blocks = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            onset_str, duration_str, stage = line.strip().split(",")
            blocks.append((float(onset_str), float(duration_str), stage))
    return blocks


def blocks_to_epoch_labels(blocks: list[tuple[float, float, str]], n_samples_native: int, native_fs: int) -> tuple[list[str], list[float]]:
    """
    Découpe chaque bloc (qui peut couvrir plusieurs époques de 30s, comme les
    blocs d'annotation Sleep-EDF) en sous-époques de 30s,
    exactement la même logique que edf_loader.py::segment_epochs(), mais pour le format texte DCSM.

    Les blocs dont le stade n'est pas dans DCSM_STAGE_TO_SLEEP_EDF_LABEL sont
    ignorés (aucun vu dans les fichiers inspectés, mais garde-fou par cohérence
    avec segment_epochs(), qui ignore de même "Sleep stage ?")
    """
    stage_labels = []
    onsets_sec = []
    for onset, duration, stage in blocks:
        if stage not in DCSM_STAGE_TO_SLEEP_EDF_LABEL:
            continue
        mapped_label = DCSM_STAGE_TO_SLEEP_EDF_LABEL[stage]
        n_sub_epochs = int(round(duration / EPOCH_SEC))
        for i in range(n_sub_epochs):
            epoch_onset = onset + i * EPOCH_SEC
            if (epoch_onset + EPOCH_SEC) * native_fs > n_samples_native:
                continue  # dépasserait la fin du signal, garde-fou défensif
            stage_labels.append(mapped_label)
            onsets_sec.append(epoch_onset)
    return stage_labels, onsets_sec


def load_dcsm_record(subject_dir: Path) -> dict:
    """
    Voici le Pipeline complet pour UN sujet DCSM: HDF5 + hypnogram.ids -> époques de 30s
    à 100Hz, alignées, après trim de Wake, même forme de sortie que
    edf_loader.py::build_record_arrays() (clés "signals"/"labels_bin")

    `subject_dir` : dossier contenant `psg.h5` et `hypnogram.ids` pour ce sujet
    (voir scripts/10_fetch_dcsm_subset.py).
    """
    h5_path = subject_dir / "psg.h5"
    hyp_path = subject_dir / "hypnogram.ids"

    with h5py.File(h5_path, "r") as f:
        native_fs = int(f.attrs["sample_rate"])
        channels_group = f["channels"]
        missing = [ch for ch in DCSM_CHANNEL_NAMES if ch not in channels_group]
        if missing:
            raise ValueError(f"{subject_dir.name} : canal(aux) manquant(s) {missing} (disponibles : {list(channels_group.keys())})")
        native_signals = np.stack([channels_group[ch][:] for ch in DCSM_CHANNEL_NAMES], axis=0)  # (3, n_samples_natifs)
        native_signals = native_signals * MICROVOLTS_TO_VOLTS  # µV -> V, voir la constante ci-dessus

    blocks = parse_hypnogram_ids(hyp_path)
    stage_labels, onsets_sec = blocks_to_epoch_labels(blocks, native_signals.shape[1], native_fs)
    if not stage_labels:
        raise ValueError(f"Aucune époque valide trouvée dans {hyp_path}")

    # Rééchantillonnage natif (256Hz) -> FS_HZ (100Hz) sur le signal ENTIER avant
    # découpage en époques (plus efficace que rééchantillonner époque par époque).
    #
    # resample_poly réduit automatiquement la fraction FS_HZ/native_fs et applique
    # un filtre anti-repliement (contrairement à un simple sous-échantillonnage).
    resampled = resample_poly(native_signals, FS_HZ, native_fs, axis=1).astype(np.float32)

    n_epochs = len(stage_labels)
    signals = np.zeros((n_epochs, len(DCSM_CHANNEL_NAMES), EPOCH_LEN), dtype=np.float32)
    for i, onset in enumerate(onsets_sec):
        start = int(round(onset * FS_HZ))
        signals[i] = resampled[:, start:start + EPOCH_LEN]

    stage_labels = np.array(stage_labels)
    labels_bin = np.array([STAGE_TO_BINARY[s] for s in stage_labels])

    epochs = {
        "signals": signals,
        "labels_bin": labels_bin,
        "stage_labels": stage_labels,
        "onsets_sec": np.array(onsets_sec),
    }
    return trim_wake_buffer(epochs, buffer_min=WAKE_BUFFER_MIN)
