"""
Fonctions de perte pour la tâche binaire REM, en remplacement de la perte à 3
hyperparamètres du papier original d'AttnSleep (calibrée pour leur problème à 5
classes N1/N3, pas pertinente pour notre tâche binaire)
Voir doc/ARCHITECTURE.md section 5.

Les 2 options ci-dessous servent le même but (compenser le déséquilibre REM composant environ
13-20% des époques, voir le Jalon 2) par 2 mécanismes différents :
  - `WeightedCrossEntropy`: Vient pondèrer la perte de chaque CLASSE (REM compte plus
    "cher" qu'une erreur sur la classe majoritaire)
  - `FocalLoss`: Pondère la perte de chaque EXEMPLE individuel selon sa
    difficulté (un exemple déjà bien classé avec confiance contribue peu à la
    perte, qu'il soit REM ou non, ça force le réseau à se concentrer sur les
    exemples qu'il rate encore)
"""

import torch
from torch import nn
from torch.nn import functional as F


def compute_class_weights(labels: torch.Tensor, num_classes: int = 2) -> torch.Tensor:
    """
    Calcule un poids par classe, inversement proportionnel à sa fréquence
    dans `labels`, la classe minoritaire (REM) reçoit un poids plus élevé,
    pour que ses erreurs comptent plus dans la perte totale

    Normalisé pour que les poids somment à `num_classes` (donc une moyenne de
    1.0) plutôt que d'utiliser l'inverse brut des fréquences, ça garde
    l'échelle de la perte pondérée comparable à une perte non-pondérée, plus
    facile à comparer entre expériences avec des compositions de données
    (et donc des déséquilibres) légèrement différentes

    Exemple concret:
    80% classe 0, 20% classe 1 (sur 100 exemples : 80 et 20) -> poids = [100/(2*80), 100/(2*20)] = [0.625, 2.5],
    la classe 1 (minoritaire) pèse 4x plus que la classe 0 dans la perte,
    exactement l'inverse de son rapport de fréquence (0.2 vs 0.8)
    """
    labels = torch.as_tensor(labels)
    counts = torch.bincount(labels, minlength=num_classes).float()
    if (counts == 0).any():
        raise ValueError(f"Au moins une classe est absente de `labels` (comptes : {counts.tolist()}).")
    return counts.sum() / (num_classes * counts)


class WeightedCrossEntropy(nn.Module):
    """
    Cross-entropy standard, mais où chaque classe est pondérée selon
    `class_weights` (voir compute_class_weights() ci-dessus pour la calculer à
    partir des vraies données d'entraînement)

    `register_buffer` (plutôt qu'un simple attribut):
    Ca fait "suivre" `class_weights` automatiquement quand on appelle `.to(device)` sur cette
    perte (exemple `.to("cuda")`), sans ça, les poids resteraient sur CPU pendant
    que les logits du modèle seraient sur GPU, ce qui ferait planter le calcul avec une erreur du genre 'device mismatch'
    """

    def __init__(self, class_weights: torch.Tensor):
        super().__init__()
        self.register_buffer("class_weights", class_weights)

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        return F.cross_entropy(logits, targets, weight=self.class_weights)


class FocalLoss(nn.Module):
    """
    Focal loss (de Lin et al., 2017):
    FL = (1 - p_t)^gamma * CE,
    où `p_t` est la probabilité que le modèle assigne à la VRAIE classe

    Intuition:
    Si le modèle est déjà confiant ET correct sur un exemple (p_t proche de 1),
    le facteur `(1 - p_t)^gamma` est proche de 0,
    cet exemple contribue donc très peu à la perte totale, peu importe sa classe

    À l'inverse, un exemple mal classé (p_t faible) garde presque toute sa
    perte CE d'origine.
    `gamma=0` annule complètement cet effet: FocalLoss
    devient alors identique à la cross-entropy standard (voir test associé).

    `class_weights` est optionnel ici: On peut combiner les 2 mécanismes
    (pondération par classe ET par difficulté) si la pondération seule ne
    suffit pas à améliorer le rappel REM (voir doc/ARCHITECTURE.md section 5)
    """

    def __init__(self, gamma: float = 2.0, class_weights: torch.Tensor | None = None):
        super().__init__()
        self.gamma = gamma
        if class_weights is not None:
            self.register_buffer("class_weights", class_weights)
        else:
            # Pas de buffer enregistré du tout si pas de poids, ca évite d'avoir
            # un buffer "None" qui compliquerait .to(device)/state_dict() pour rien
            self.class_weights = None

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        # reduction="none": On veut la perte PAR EXEMPLE (pas déjà moyennée),
        # pour pouvoir appliquer le facteur (1-p_t)^gamma individuellement à
        # chacune avant de faire notre propre moyenne à la fin
        ce_loss = F.cross_entropy(logits, targets, weight=self.class_weights, reduction="none")

        # CE = -log(p_t)  =>  p_t = exp(-CE)
        # Pas besoin de softmax séparé sur les logits:
        # cross_entropy nous a déjà donné -log(p_t) directement
        p_t = torch.exp(-ce_loss)
        focal_term = (1 - p_t) ** self.gamma

        return (focal_term * ce_loss).mean()
