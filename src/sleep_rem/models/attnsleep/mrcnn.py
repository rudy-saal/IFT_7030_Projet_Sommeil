"""
MRCNN ("Multi-Resolution CNN") : le Front-end à convolution d'AttnSleep, qui
transforme un signal brut (de 3000 points) en une séquence de features
pour le bloc d'attention (TCE) qui vient après. Voir le doc/ARCHITECTURE.md à la section 5.

L'architecture est reprise telle quelle du papier (Eldele et al. 2021), leurs
hyperparamètres (kernel size, strides, paddings) étaient déjà calibrés pour
notre cas précis: Un signal de 3000 points à 100Hz (des epochs de 30s).
La seule adaptation de notre équipe est la suivante: `in_channels` devient un paramètre (1, 2, ou 3 selon
qu'on utilise EOG seul, EEG seul, ou EEG+EOG) plutôt que fixé à 1 (EEG mono-canal
dans le papier original), voir la note sur `in_channels=3` plus bas.
"""

import torch
from torch import nn


class MRCNN(nn.Module):
    """2 branches convolutives parallèles, qui regardent le même signal d'entrée
    à 2 "résolutions" différentes :

    - `features1` (petit noyau, 50): Plus sensible aux détails temporels les plus fins,
      c'est utile pour les fréquences /ondes plus rapides (alpha/thêta).
    - `features2` (grand noyau, 400): "Voit" une plus grande portion du signal
      d'un coup, utile pour les fréquences plus lentes (delta).

    UN point important sur la manière dont les 2 branches sont recombinées: On les
    concatène le long de l'axe SÉQUENCE (dim=2), et pas le long de l'axe des canaux
    de caractéristiques (dim=1). Les 2 branches produisent chacune 128 canaux de
    caractéristiques, mais à des longueurs de séquence différentes (la branche à
    grand noyau réduit plus agressivement la longueur), en les mettant bout à
    bout dans le temps plutôt que ,stackées' en canaux, le bloc d'attention qui suit
    (TCE) peut ensuite "voir" les deux résolutions comme des positions
    différentes dans une seule séquence.

    Note sur `in_channels=3` (configuration EEG+EOG): On utilise ICI une seule
    instance de MRCNN avec `in_channels=3` (le tout premier Conv1d de chaque
    branche mélange les 3 canaux d'entrée ensemble dès la première couche),
    plutôt que de dupliquer tout le bloc MRCNN une fois par signal (ce que
    suggérerait une lecture mot pour mot du papier original qui était pensé pour un seul canal).
    C'est l'adaptation que notre équipe a choisie: C'est plus simple à implémenter, et le
    réseau peut de toute façon apprendre lui-même à combiner les canaux dans ses
    poids plutôt qu'on le lui impose par construction.
    """

    def __init__(self, in_channels: int, dropout_rate: float = 0.5):
        super().__init__()
        gelu = nn.GELU()

        # Branche #1: Petit noyau (résolution temporelle fine).
        # bias=False sur les Conv1d suivis d'un BatchNorm1d, le BatchNorm a déjà
        # son propre terme de décalage d'appris, un biais sur la conv serait redondant
        self.features1 = nn.Sequential(
            nn.Conv1d(in_channels, 64, kernel_size=50, stride=6, padding=24, bias=False),
            nn.BatchNorm1d(64),
            gelu,
            nn.MaxPool1d(kernel_size=8, stride=2, padding=4),
            nn.Dropout(dropout_rate),
            nn.Conv1d(64, 128, kernel_size=8, stride=1, padding=4, bias=False),
            nn.BatchNorm1d(128),
            gelu,
            nn.Conv1d(128, 128, kernel_size=8, stride=1, padding=4, bias=False),
            nn.BatchNorm1d(128),
            gelu,
            nn.MaxPool1d(kernel_size=4, stride=4, padding=2),
        )

        # Branche 2: Un grand noyau (résolution temporelle grossière, plus sensible
        # aux basses fréquences comme dans le cas de la bande delta)
        self.features2 = nn.Sequential(
            nn.Conv1d(in_channels, 64, kernel_size=400, stride=50, padding=200, bias=False),
            nn.BatchNorm1d(64),
            gelu,
            nn.MaxPool1d(kernel_size=4, stride=2, padding=2),
            nn.Dropout(dropout_rate),
            nn.Conv1d(64, 128, kernel_size=7, stride=1, padding=3, bias=False),
            nn.BatchNorm1d(128),
            gelu,
            nn.Conv1d(128, 128, kernel_size=7, stride=1, padding=3, bias=False),
            nn.BatchNorm1d(128),
            gelu,
            nn.MaxPool1d(kernel_size=2, stride=2, padding=1),
        )

        self.dropout = nn.Dropout(dropout_rate)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """x : (batch, in_channels, 3000) -> (batch, 128, 80).

        128 = nombre de canaux de caractéristiques (identique pour les 2
        branches, par construction).
        80 = longueur de séquence combinée (64 de la branche 1 + 16 de la branche 2),
        c'est cette valeur "80" qui explique pourquoi d_model=80 a été choisi pour le bloc d'attention (TCE):
        elle doit correspondre exactement à cette longueur de séquence en sortie d'ici.
        """
        out1 = self.features1(x)
        out2 = self.features2(x)
        combined = torch.cat([out1, out2], dim=2)  # concatène le long de la séquence, pas des canaux
        return self.dropout(combined)
