"""Tests for src/sleep_rem/models/attnsleep/model.py.

Tensors factices, AttnSleep assemble MRCNN+AFR+TCE (déjà testés
auparavant dans d'autres fichiers), donc ces tests se concentrent sur la
composition elle-même (formes de bout en bout, device GPU), pas sur la
logique interne de chaque bloc
"""

import pytest
import torch

from sleep_rem.models.attnsleep.model import AttnSleep


@pytest.mark.parametrize("in_channels", [1, 2, 3])
@pytest.mark.parametrize("batch_size", [1, 8])
def test_attnsleep_output_shape(in_channels: int, batch_size: int) -> None:
    """
    Respecte le contrat d'interface commun à tous les modèles du projet (doc/ARCHITECTURE.md section 3):
    (batch, in_channels, 3000) -> (batch, 2)
    """
    model = AttnSleep(in_channels=in_channels)
    x = torch.randn(batch_size, in_channels, 3000)

    output = model(x)

    assert output.shape == (batch_size, 2)


def test_attnsleep_output_is_raw_logits_not_probabilities() -> None:
    """
    La sortie ne doit PAS passer par un softmax interne, WeightedCrossEntropy/
    FocalLoss (losses.py) s'en chargent eux-mêmes.
    Un signe simple que ce n'est pas déjà une distribution de probabilité:
    La somme des 2 sorties par échantillon n'est (presque) jamais exactement 1
    """
    model = AttnSleep(in_channels=2)
    x = torch.randn(5, 2, 3000)

    output = model(x)
    row_sums = output.sum(dim=1)

    assert not torch.allclose(row_sums, torch.ones(5), atol=1e-4)


def test_attnsleep_backprop_updates_all_parameters() -> None:
    """
    Vérification end-to-end:
    Après un step d'entraînement factice, TOUS les paramètres (MRCNN, AFR, TCE, classifieur final)
    doivent avoir reçu un gradient non-nul,
    si un bloc était accidentellement "déconnecté" du graphe de calcul (exemple: mauvais branchement entre 2 modules),
    certains paramètres resteraient à `grad=None` sans que rien ne plante autrement
    """
    model = AttnSleep(in_channels=3)
    x = torch.randn(4, 3, 3000)
    labels = torch.tensor([0, 1, 0, 1])

    logits = model(x)
    loss = torch.nn.functional.cross_entropy(logits, labels)
    loss.backward()

    params_without_grad = [name for name, p in model.named_parameters() if p.grad is None]
    assert params_without_grad == []


@pytest.mark.skipif(not torch.cuda.is_available(), reason="GPU non disponible sur cette machine")
def test_attnsleep_runs_on_gpu() -> None:
    """
    Vérification explicite:
    Confirme que le modèle ET ses tenseurs sont bien sur le GPU, pas juste que le code
    tourne sans erreur (qui pourrait très bien se produire silencieusement sur
    CPU aussi), c'est exactement le genre de vérification qui aurait détecté
    le problème torch CPU-only découvert avant de commencer ce chantier
    """
    device = torch.device("cuda")
    model = AttnSleep(in_channels=3).to(device)
    x = torch.randn(4, 3, 3000, device=device)

    output = model(x)

    assert output.device.type == "cuda"
    assert all(p.device.type == "cuda" for p in model.parameters())
