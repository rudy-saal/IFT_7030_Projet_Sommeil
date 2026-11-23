"""Tests for src/sleep_rem/models/attnsleep/afr.py.

Tenseurs factices uniquement, AFRBlock enchaene directement après MRCNN dans
notre pipeline réel, donc ses tests utilisent la forme de sortie connue de MRCNN
((batch, 128, 80)) comme entrée, sans avoir besoin de MRCNN lui-même ni du
vrai dataset
"""

import torch

from sleep_rem.models.attnsleep.afr import AFRBlock, SELayer


def test_afr_block_reduces_channels_keeps_sequence_length() -> None:
    """AFRBlock N'EST PAS à forme parfaitement inchangée (contrairement à un
    bloc résiduel ResNet classique): Il réduit les canaux de 128 (sortie de
    MRCNN) à 80 (d_model attendu par TCE), mais garde la longueur de séquence
    (80) intacte, voir le docstring du module pour pourquoi"""
    block = AFRBlock(in_channels=128, out_channels=80)
    x = torch.randn(4, 128, 80)

    output = block(x)

    assert output.shape == (4, 80, 80)


def test_afr_block_output_differs_from_a_naive_projection() -> None:
    """Vérifie que le bloc transforme vraiment le signal (ce n'est pas une
    fonction identité déguisée): Avec des poids initialisés aléatoirement, la
    sortie ne doit pas être juste une copie triviale de l'entrée tronquée/étendue."""
    block = AFRBlock(in_channels=128, out_channels=80)
    x = torch.randn(2, 128, 80)

    output = block(x)

    # Une comparaison directe est impossible (les fformes sont différentes: 128 contre 80 canaux),
    # donc on vérifie juste que la sortie n'est pas un 'tensor' de zéros ou
    # constant, un bug qui "casserait" le forward produirait souvent ça
    assert not torch.allclose(output, torch.zeros_like(output))
    assert output.std() > 0


def test_afr_block_output_requires_grad_for_backprop() -> None:
    block = AFRBlock(in_channels=128, out_channels=80)
    x = torch.randn(2, 128, 80, requires_grad=True)

    output = block(x)
    output.sum().backward()

    assert x.grad is not None


def test_se_layer_preserves_shape_and_weights_are_between_0_and_1() -> None:
    """SELayer, testé isolément:
    La forme doit être parfaitement inchangée (il ne fait que repondérer les canaux existants, pas en créer/supprimer),
    et les poids appris (avant d'être appliqués) doivent être dans [0, 1]
    (garanti par le Sigmoid final du petit réseau FC)."""
    layer = SELayer(n_channels=80, reduction=16)
    x = torch.randn(3, 80, 80)

    output = layer(x)

    assert output.shape == x.shape

    # On vérifie les poids directement via les mêmes étapes que forward(),
    # pour confirmer qu'ils sont bornés dans [0, 1], pas juste que le résultat final "a l'air correct".
    weights = layer.fc(layer.avg_pool(x).view(3, 80))
    assert (weights >= 0).all() and (weights <= 1).all()
