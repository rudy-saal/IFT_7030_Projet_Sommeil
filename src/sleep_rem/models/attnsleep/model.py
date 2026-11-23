"""
Voici AttnSleep au complet:
MRCNN -> AFR -> TCE -> pooling -> classification
Voir le doc/ARCHITECTURE.md à la section 5 pour le contexte, et mrcnn.py/afr.py/tce.py
pour le détail de chaque bloc (déjà implémentés et testés individuellement lors des
étapes précédentes)

Hyperparamètres d'entraînement de référence (configs/model/attnsleep.yaml,
utilisés pour un autre model):
Batch 128, Adam lr 1e-3 -> 1e-4 après 10 epochs, weight decay 1e-3, ~100 époques
"""

import torch
from torch import nn

from sleep_rem.models.attnsleep.afr import AFRBlock
from sleep_rem.models.attnsleep.mrcnn import MRCNN
from sleep_rem.models.attnsleep.tce import TCE


class AttnSleep(nn.Module):
    """
    Assemble les 3 blocs déjà testés individuellement,
    puis ajoute le "pooling + classification" final:
    Rien de nouveau au nvieau architecture ici, on fait juste de la composition

    Suit le contrat d'interface commun à tous les modèles PyTorch de notre projet
    (voir doc/ARCHITECTURE.md section 3):
    entrée `(batch, in_channels, 3000)`, sortie `(batch, 2)`, des LOGITS bruts,
    pas des probabilités (pas de softmax ici,
    `nn.CrossEntropyLoss`/`WeightedCrossEntropy` l'appliquent eux-mêmes en
    interne pendant l'entraînement, en rajouter un ici serait redondant et
    pourrait même fausser le calcul de Loss)
    """

    def __init__(self, in_channels: int, num_classes: int = 2, d_model: int = 80, num_heads: int = 5):
        super().__init__()
        self.mrcnn = MRCNN(in_channels=in_channels)
        # AFR réduit toujours de 128 (sortie fixe de MRCNN) vers d_model, voir
        # afr.py: ce 128 n'est PAS configurable, c'est une conséquence directe
        # de l'architecture de MRCNN
        # (64 canaux x 2 branches concaténées... en fait 128 par branche, voir mrcnn.py),
        # donc on le laisse en dur ici
        self.afr = AFRBlock(in_channels=128, out_channels=d_model)
        self.tce = TCE(d_model=d_model, num_heads=num_heads)
        self.classifier = nn.Linear(d_model, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """x: (batch, in_channels, 3000) -> logits (batch, num_classes)"""
        features = self.mrcnn(x)  # (batch, 128, 80)
        features = self.afr(features)  # (batch, 80, 80)
        features = self.tce(features)  # (batch, seq_len=80, d_model=80)

        # Pooling global:
        # Résume toute la séquence (80 positions) en UN seul vecteur par échantillon,
        # en moyennant sur l'axe de la séquence (dim=1)
        # C'est ce vecteur résumé qui sert ensuite à la classification binaire,
        # on n'a plus besoin de savoir OÙ dans la séquence l'information REM
        # était la plus forte, juste si elle y était
        pooled = features.mean(dim=1) # (batch, d_model)

        return self.classifier(pooled) # (batch, num_classes)


def make_attnsleep(in_channels: int) -> AttnSleep:
    """Factory pour models/registry.py (convention décidée le 2026-11-19, voir le
    docstring de registry.py) : construit un AttnSleep "frais" (poids initialisés,
    pas encore entraîné), prêt à être passé à training/train.py::train_torch_model().

    Les autres hyperparamètres (num_classes, d_model, num_heads) gardent leurs
    valeurs par défaut de AttnSleep.__init__ - déjà calibrées pour notre tâche
    binaire (voir doc/ARCHITECTURE.md section 5), rien à exposer de plus ici pour
    l'instant.
    """
    return AttnSleep(in_channels=in_channels)
