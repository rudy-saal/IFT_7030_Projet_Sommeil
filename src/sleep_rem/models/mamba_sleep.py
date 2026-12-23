"""
Essai expérimental de la reproduction d'un modèle Mamba,
notre 7e famille de modèle (voir doc/ARCHITECTURE.md section 4),
inspiré de Zhang et al.: *Mamba-based Deep Learning Approach for Sleep Staging
on a Wireless Multimodal Wearable System without Electroencephalography*,
Sleep (2026), preprint arXiv:2412.15947.

**Adaptation, pas reproduction** : L'article original n'UTILISE PAS l'EEG, le
signal vient d'un wearable (ECG, accéléromètre, PPG, température), sur un
dataset clinique fermé, pour une tâche de risque de maladie (le scoring de
sommeil n'y est qu'une validation secondaire).
Sleep-EDF ne fournit ni ECG, ni PPG, ni accéléromètre, seulement EEG/EOG.
On reprend ici l'ARCHITECTURE elle-même (modalité-agnostique en principe),
appliquée à nos 3 canaux Sleep-EDF et notre tâche de classification binaire REM.

Architecture (fidèle à la description de l'article):
  1. Spectrogramme log-magnitude (STFT, fenêtre de Hamming) calculé sur des
     fenêtres de **1 seconde** (100 points à 100Hz, PAS notre granularité
     habituelle de 30s) -> résolution fréquentielle de 1Hz, 51 bins (0-50Hz)

  2. MLP d'entrée élément par élément: `51*in_channels -> 100 -> 10`

  3. Bloc Mamba BIDIRECTIONNEL à 3 couches (2 piles de 3 `mamba_ssm.Mamba`,
     une par sens, sorties concaténées)

  4. MLP de sortie élément par élément: `2*10 -> 2` (logits REM binaires)

  5. Agrégation: Moyenne des logits sur des blocs de 30 fenêtres de 1s -> 1
     logit par époque de 30s (notre granularité standard pour le reste du
     pipeline/les métriques).

Environ ~=70K paramètres dans l'article (le plus léger de tout le projet, comparer à
TinySleepNet ~=1.5M, AttnSleep ≈850K), Mamba étant linéaire en longueur de
séquence (pas quadratique comme l'attention), on peut dérouler une NUIT
ENTIÈRE d'un coup (jusqu'à ~75 000 pas de 1s) sans avoir besoin de découper en
chunks avec un état transmis entre mini-batches, contrairement au LSTM de
TinySleepNet (voir tinysleepnet.py), une simplification bienvenue côté
entraînement (voir scripts/13_train_mamba_sleep.py), le prix à payer étant un
batch_size=1 nuit à la fois (pas de parallélisme inter-nuits).

** (ATTETNTION) Dépendance `mamba_ssm`: Linux uniquement** (noyaux CUDA compilés, pas de
support Windows officiel).
Ce module ET son script d'entraînement doivent
tourner depuis WSL2 (voir le docstring de scripts/13_train_mamba_sleep.py
pour la procédure d'installation complète), import différé
(`_import_mamba()`) pour que le reste du projet (registry.py, tests, etc.)
continue de fonctionner normalement côté Windows même sans `mamba_ssm`
installé
"""

import math

import torch
from torch import nn

from sleep_rem.config import EPOCH_LEN, EPOCH_SEC, FS_HZ

WINDOW_SIZE = FS_HZ  # fenêtres de 1 seconde (100 points à 100Hz), voir docstring
N_WINDOWS_PER_EPOCH = EPOCH_LEN // WINDOW_SIZE  # 3000 / 100 = 30
N_FREQ_BINS = WINDOW_SIZE // 2 + 1  # 51 bins (rfft d'une fenêtre réelle de 100 points)

MLP_HIDDEN = 100
D_MODEL = 10
N_MAMBA_LAYERS = 3
N_CLASSES = 2

# Epsilon pour le log du spectrogramme (évite log(0) sur un silence/plat parfait)
LOG_MAGNITUDE_EPS = 1e-8


def _import_mamba():
    """
    Import différé de `mamba_ssm`, seulement nécessaire au moment de
    construire/utiliser le modèle, pas au moment d'importer ce fichier (voir
    docstring du module: Permet à registry.py/tests de s'importer
    normalement côté Windows même sans `mamba_ssm` installé)
    """
    try:
        from mamba_ssm import Mamba
    except ImportError as exc:
        raise ImportError(
            "mamba_ssm est introuvable - ce modèle nécessite Linux (ex. WSL2), "
            "voir le docstring de scripts/13_train_mamba_sleep.py pour la procédure d'installation."
        ) from exc
    return Mamba


def epochs_to_spectrogram_sequence(signals: torch.Tensor) -> torch.Tensor:
    """
    Transforme un lot d'epochs `(n_epochs, in_channels, 3000)` en une
    séquence de features spectrales `(n_epochs * 30, in_channels * 51)`, une
    ligne par fenêtre de 1 seconde, canaux concaténés.
    `n_epochs` peut être une nuit entière (voir docstring du module)
    ou un sous-ensemble, le résultat s'enchaîne de la même façon dans les deux cas tant que l'ordre
    des époques est respecté (jamais mélangé).
    """
    n_epochs, in_channels, epoch_len = signals.shape

    windows = signals.reshape(n_epochs, in_channels, N_WINDOWS_PER_EPOCH, WINDOW_SIZE)
    hamming = torch.hamming_window(WINDOW_SIZE, device=signals.device, dtype=signals.dtype)
    windows = windows * hamming

    spectrum = torch.fft.rfft(windows, dim=-1)  # (n_epochs, in_channels, 30, 51), complexe
    log_magnitude = torch.log(spectrum.abs() + LOG_MAGNITUDE_EPS)

    # (n_epochs, in_channels, 30, 51) -> (n_epochs, 30, in_channels, 51) -> (n_epochs*30, in_channels*51)
    log_magnitude = log_magnitude.permute(0, 2, 1, 3).contiguous()
    return log_magnitude.reshape(n_epochs * N_WINDOWS_PER_EPOCH, in_channels * N_FREQ_BINS)


class MambaSleepNet(nn.Module):
    """
    Voir la docstring du module pour l'architecture complète.
    `forward()` attend `signals` = UNE NUIT ENTIÈRE (toutes ses époques, dans l'ordre
    chronologique), pas un lot i.i.d. d'époques mélangées comme les 6 autres
    modèles du registre, voir le script scripts/13_train_mamba_sleep.py
    """

    def __init__(self, in_channels: int):
        super().__init__()
        Mamba = _import_mamba()

        input_dim = in_channels * N_FREQ_BINS
        self.input_mlp = nn.Sequential(
            nn.Linear(input_dim, MLP_HIDDEN),
            nn.ReLU(),
            nn.Linear(MLP_HIDDEN, D_MODEL),
        )

        self.forward_mamba = nn.ModuleList([Mamba(d_model=D_MODEL) for _ in range(N_MAMBA_LAYERS)])
        self.backward_mamba = nn.ModuleList([Mamba(d_model=D_MODEL) for _ in range(N_MAMBA_LAYERS)])

        self.output_mlp = nn.Linear(2 * D_MODEL, N_CLASSES)

    def forward(self, signals: torch.Tensor) -> torch.Tensor:
        """
        `signals`: (n_epochs, in_channels, 3000).
        Retourne les logits (n_epochs, 2),
        un par époque de 30s (après agrégation des 30 fenêtres de 1s qui la composent)
        """
        n_epochs = signals.shape[0]

        features = epochs_to_spectrogram_sequence(signals)  # (n_epochs*30, input_dim)
        x = self.input_mlp(features).unsqueeze(0)  # (1, n_epochs*30, d_model)

        forward_out = x
        for layer in self.forward_mamba:
            forward_out = layer(forward_out)

        backward_out = x.flip(dims=[1])
        for layer in self.backward_mamba:
            backward_out = layer(backward_out)
        backward_out = backward_out.flip(dims=[1])

        combined = torch.cat([forward_out, backward_out], dim=-1)  # (1, n_epochs*30, 2*d_model)
        logits_per_window = self.output_mlp(combined).squeeze(0)  # (n_epochs*30, 2)

        # Moyenne des logits des 30 fenêtres de 1s de chaque époque -> 1 logit/époque.
        return logits_per_window.reshape(n_epochs, EPOCH_SEC, N_CLASSES).mean(dim=1)


def make_mamba_sleep(in_channels: int) -> MambaSleepNet:
    """
    Factory suivant la convention de notre registre (voir registry.py), bien que
    ce modèle ne soit PAS entraîné/évalué via le harnais générique
    `train_or_load_model()` (voir docstring du module), exposée ici pour que
    le registre reste la source unique de vérité sur les modèles du projet.
    Lève `ImportError` si `mamba_ssm` n'est pas installé (voir `_import_mamba`)
    """
    return MambaSleepNet(in_channels)
