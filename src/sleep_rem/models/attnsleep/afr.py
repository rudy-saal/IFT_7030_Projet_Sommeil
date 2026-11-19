"""AFR (Adaptive Feature Recalibration):
Un bloc résiduel squeeze-and-excitation, repris du papier (Eldele et al. 2021),
voir doc/ARCHITECTURE.md section 5.

(Petite note!) Attention aux deux sens différents du mot "canal" dans ce fichier:
Il s'agit ICI des 128 canaux de CARACTÉRISTIQUES produits par MRCNN (des features apprises
par le réseau), pas des 'channels' EEG/EOG du signal physiologique (1/2/3) utilisés
ailleurs dans le projet (exemple: CHANNEL_CONFIGS dans config.py).
Les deux notions, n'ont rien à voir l'une avec l'autre, malgré qu'elle partage le même nom

Voici le role de ce bloc dans le pipeline AttnSleep complet:
MRCNN produit (batch, 128, 80), 128 canaux de caractéristiques, 80 positions de séquence.
Le bloc d'attention (TCE) qui suit a besoin que chaque position de la séquence soit
représentée par un vecteur de dimension (`d_model=80`) (voir configs/model/attnsleep.yaml).
AFR doit donc RÉDUIRE les canaux de 128 à 80, ce n'est PAS un bloc résiduel à
forme parfaitement inchangée (comme un bloc ResNet classique le serait):
La longueur de séquence (80) reste la même, mais le nombre de canaux change.
C'est pour ça qu'on utilise un "downsample" (projection 1x1) sur le raccourci résiduel
lui-même, comme dans ResNet quand les dimensions d'entrée/sortie diffèrent.
"""

import torch
from torch import nn


class SELayer(nn.Module):
    """Squeeze-and-Excitation:
    Apprend à pondérer chaque canal de caractéristiques par son "importance" pour cet échantillon précis,
    plutôt que de traiter tous les canaux de façon égale.

    "Squeeze": AdaptiveAvgPool1d(1) résume chaque canal (toute sa séquence) en
    UNE seule valeur (son averge/moyenne), on "compresse" l'information temporelle pour
    ne garder qu'un résumé global par canal.

    "Excitation": Un petit réseau (de 2 couches `Linear`) apprend, à partir de ces
    résumés, un poids entre 0 et 1 par canal (via `Sigmoid`), les canaux jugés
    importants pour cet échantillon reçoivent un poids proche de 1, les autres
    sont atténués.
    On multiplie ensuite le signal original par ces poids
    """

    def __init__(self, n_channels: int, reduction: int = 16):
        super().__init__()
        self.avg_pool = nn.AdaptiveAvgPool1d(1)
        self.fc = nn.Sequential(
            # channel -> channel/reduction -> channel: Comme un "goulot d'étranglement"
            # qui force le réseau à résumer l'information plutôt que de juste
            # mémoriser une relation triviale par canal
            nn.Linear(n_channels, n_channels // reduction, bias=False),
            nn.ReLU(inplace=True),
            nn.Linear(n_channels // reduction, n_channels, bias=False),
            nn.Sigmoid(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (batch, n_channels, seq_len)
        batch_size, n_channels, _ = x.shape
        # (batch, n_channels)
        squeezed = self.avg_pool(x).view(batch_size, n_channels)
        # (batch, n_channels, 1)
        weights = self.fc(squeezed).view(batch_size, n_channels, 1)
        return x * weights  # diffusé (broadcast) sur toute la séquence


class AFRBlock(nn.Module):
    """Le Bloc résiduel:
    2 convolutions (qui réduisent de 128 a 80 canaux) + SE (qui pondère les
    canaux) + un raccourci résiduel (avec sa propre projection 1x1, puisque
    `in_channels` n'est pas égal `out_channels` ici)

    kernel_size=3 (avec padding=1) sur les 2 convolutions principales:
    Préserve la longueur de séquence (seq_len reste 80), seul le nombre de canaux change
    """

    def __init__(self, in_channels: int = 128, out_channels: int = 80, reduction: int = 16):
        super().__init__()
        self.conv1 = nn.Conv1d(in_channels, out_channels, kernel_size=3, padding=1, bias=False)
        self.bn1 = nn.BatchNorm1d(out_channels)
        self.conv2 = nn.Conv1d(out_channels, out_channels, kernel_size=3, padding=1, bias=False)
        self.bn2 = nn.BatchNorm1d(out_channels)
        self.se = SELayer(out_channels, reduction)
        self.relu = nn.ReLU(inplace=True)

        # Le raccourci résiduel: comme in_channels != out_channels, on ne peut pas
        # juste additionner x au résultat (car les formes ne correspondraient pas), alo0rs
        # on projette d'abord x avec une conv 1x1 (qui ne fait QUE changer le
        # nombre de canaux, sans mélanger les positions de la séquence entre elles)
        self.downsample = nn.Sequential(
            nn.Conv1d(in_channels, out_channels, kernel_size=1, bias=False),
            nn.BatchNorm1d(out_channels),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """x : (batch, 128, 80) -> (batch, 80, 80)
        Seul le nombre de canaux change (128 -> 80);
        La longueur de séquence (80) est préservée"""
        residual = self.downsample(x)

        out = self.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        out = self.se(out)

        out = out + residual # connexion résiduelle (addition, pas concaténation)
        return self.relu(out)
