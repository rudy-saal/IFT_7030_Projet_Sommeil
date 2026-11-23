"""Tests for src/sleep_rem/models/attnsleep/mrcnn.py.

Tout ici est sur des tenseurs factices (torch.randn), MRCNN est un bloc de
réseau de neurones, pas du traitement de données, donc aucun besoin du vrai
dataset pour vérifier que les dimensions (formes de tenseurs) sont correctes
"""

import pytest
import torch

from sleep_rem.models.attnsleep.mrcnn import MRCNN


@pytest.mark.parametrize("in_channels", [1, 2, 3])
@pytest.mark.parametrize("batch_size", [1, 8])
def test_mrcnn_output_shape(in_channels: int, batch_size: int) -> None:
    """128 canaux de caractéristiques, 80 positions de séquence (64 de la
    branche à petit noyau + 16 de la branche à grand noyau), peu importe
    in_channels (1=EOG seul, 2=EEG seul, 3=EEG+EOG) ou la taille de la batch"""
    model = MRCNN(in_channels=in_channels)
    x = torch.randn(batch_size, in_channels, 3000)

    output = model(x)

    assert output.shape == (batch_size, 128, 80)


def test_mrcnn_eeg_eog_uses_a_single_instance_not_three() -> None:
    """Vérifie explicitement l'adaptation documentée dans le docstring du
    module: Pour in_channels=3 (EEG+EOG), on doit avoir UNE SEULE instance de
    MRCNN dont le tout premier Conv1d de chaque branche accepte 3 canaux
    d'entrée, pas 3 MRCNN séparés fusionnés après coup"""
    model = MRCNN(in_channels=3)

    first_conv_branch1 = model.features1[0]
    first_conv_branch2 = model.features2[0]

    assert isinstance(first_conv_branch1, torch.nn.Conv1d)
    assert first_conv_branch1.in_channels == 3
    assert first_conv_branch2.in_channels == 3


def test_mrcnn_branches_use_the_documented_kernel_sizes() -> None:
    """Confirme que les tailles de noyau correspondent bien à la spec mise dans
    doc/ARCHITECTURE.md (grand noyau ~400 pour la branche delta, petit noyau
    ~50 pour la branche alpha/thêta), une erreur de copier-coller sur ces
    valeurs changerait silencieusement le comportement du modèle sans faire
    planter quoi que ce soit"""
    model = MRCNN(in_channels=1)

    assert model.features1[0].kernel_size == (50,)
    assert model.features2[0].kernel_size == (400,)


def test_mrcnn_output_requires_grad_for_backprop() -> None:
    """Vérification de bon sens: La sortie doit pouvoir être utilisée pour
    le training (backpropagation), si quelqu'un appelait .detach() ou
    torch.no_grad() par erreur quelque part dans forward(), ce test l'attraperait"""
    model = MRCNN(in_channels=2)
    x = torch.randn(2, 2, 3000, requires_grad=True)

    output = model(x)
    loss = output.sum()
    loss.backward()  # ne doit pas lever d'erreur

    assert x.grad is not None
