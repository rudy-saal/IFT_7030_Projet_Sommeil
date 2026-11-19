"""Tests for src/sleep_rem/models/attnsleep/losses.py.

Tenseurs/valeurs connues à la main, pas besoin du vrai dataset, juste de
vérifier que les formules mathématiques sont bien implémentées
"""

import pytest
import torch
from torch.nn import functional as F

from sleep_rem.models.attnsleep.losses import FocalLoss, WeightedCrossEntropy, compute_class_weights


def test_compute_class_weights_gives_more_weight_to_minority_class() -> None:
    """
    80 exemples de classe 0, 20 de classe 1, la classe minoritaire (1) doit
    recevoir un poids plus élevé, dans un rapport exactement inverse à sa
    fréquence (4x moins fréquente -> 4x plus de poids)
    """
    labels = torch.tensor([0] * 80 + [1] * 20)

    weights = compute_class_weights(labels, num_classes=2)

    assert weights[1] > weights[0]
    assert weights[0] == pytest.approx(100 / (2 * 80))
    assert weights[1] == pytest.approx(100 / (2 * 20))
    assert (weights[1] / weights[0]) == pytest.approx(4.0)


def test_compute_class_weights_raises_if_a_class_is_missing() -> None:
    """
    Si une classe n'apparaît jamais dans labels (exemple: aucun REM dans un petit
    sous-ensemble par malchance), on ne peut pas calculer un poids sensé pour
    elle (division par zéro), mieux vaut planter clairement
    """
    labels = torch.tensor([0, 0, 0])  # aucune classe 1

    with pytest.raises(ValueError):
        compute_class_weights(labels, num_classes=2)


def test_weighted_cross_entropy_matches_manual_computation() -> None:
    """
    Compare directement à un appel F.cross_entropy "à la main" avec les
    mêmes poids, confirme qu'on n'a pas interverti un argument
    """
    class_weights = torch.tensor([0.625, 2.5])
    criterion = WeightedCrossEntropy(class_weights)

    logits = torch.tensor([[2.0, 0.5], [0.1, 3.0], [1.0, 1.0]])
    targets = torch.tensor([0, 1, 1])

    expected = F.cross_entropy(logits, targets, weight=class_weights)
    assert criterion(logits, targets) == pytest.approx(expected.item())


def test_weighted_cross_entropy_buffer_moves_with_to_device() -> None:
    """
    Les poids doivent être un vrai buffer PyTorch (pas juste un attribut
    Python), sinon ils resteraient sur CPU après un .to("cuda") du model
    pendant que les logits seraient sur GPU - erreur de device mismatch
    """
    criterion = WeightedCrossEntropy(torch.tensor([0.5, 1.5]))

    assert "class_weights" in dict(criterion.named_buffers())


@pytest.mark.skipif(not torch.cuda.is_available(), reason="GPU non disponible sur cette machine")
def test_weighted_cross_entropy_works_on_gpu() -> None:
    criterion = WeightedCrossEntropy(torch.tensor([0.625, 2.5])).to("cuda")
    logits = torch.randn(4, 2, device="cuda")
    targets = torch.tensor([0, 1, 0, 1], device="cuda")

    loss = criterion(logits, targets)

    assert loss.device.type == "cuda"


def test_focal_loss_with_gamma_zero_equals_plain_cross_entropy() -> None:
    """
    Cas limite documenté dans le docstring:
    gamma=0 doit annuler l'effet du focal loss et
    redonner exactement la cross-entropy standard
    """
    criterion = FocalLoss(gamma=0.0)
    logits = torch.randn(6, 2)
    targets = torch.tensor([0, 1, 1, 0, 1, 0])

    focal = criterion(logits, targets)
    plain_ce = F.cross_entropy(logits, targets)

    assert focal.item() == pytest.approx(plain_ce.item(), abs=1e-5)


def test_focal_loss_downweights_easy_correct_examples() -> None:
    """
    Un exemple "facile" (logits très confiants ET corrects) doit avoir une
    contribution focal/CE beaucoup plus faible qu'un exemple "difficile"
    (logits qui se trompent), c'est le comportement central du focal loss
    """
    criterion_focal = FocalLoss(gamma=2.0)

    # Note: pas trop extrême (exemple: [10, -10]), ça rendrait p_t tellement proche
    # de 1.0 que la CE arrondirait exactement à 0.0 en float32, et le ratio
    # focal/CE deviendrait 0/0 (donc NaN) plutôt qu'une vraie petite valeur
    easy_logits = torch.tensor([[3.0, -3.0]])  # confiant, classe 0
    easy_target = torch.tensor([0])  # et c'est correct
    hard_logits = torch.tensor([[-10.0, 10.0]])  # très confiant, classe 1...
    hard_target = torch.tensor([0])  # mais la vraie classe est 0 (erreur flagrante)

    easy_focal = criterion_focal(easy_logits, easy_target)
    easy_ce = F.cross_entropy(easy_logits, easy_target)
    hard_focal = criterion_focal(hard_logits, hard_target)
    hard_ce = F.cross_entropy(hard_logits, hard_target)

    # Le ratio focal/CE doit être proche de 0 pour l'exemple facile (presque
    # toute la perte est annulée) et proche de 1 pour l'exemple difficile
    # (p_t proche de 0, donc (1-p_t)^gamma proche de 1, presque pas d'atténuation)
    assert (easy_focal / easy_ce) < 0.01
    assert (hard_focal / hard_ce) > 0.9


def test_focal_loss_combined_with_class_weights() -> None:
    """
    Les 2 mécanismes (pondération par classe + par difficulté) doivent
    pouvoir se combiner sans erreur, voir le docstring du module
    """
    criterion = FocalLoss(gamma=2.0, class_weights=torch.tensor([0.625, 2.5]))
    logits = torch.randn(4, 2)
    targets = torch.tensor([0, 1, 0, 1])

    loss = criterion(logits, targets)

    assert loss.item() > 0
    assert "class_weights" in dict(criterion.named_buffers())
