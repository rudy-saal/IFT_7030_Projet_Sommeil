"""Tests for src/sleep_rem/models/registry.py.

Tenseurs factices, vérifie seulement que la convention de registre (décidée le
2026-11-19, voir le docstring de registry.py) est bien respectée par l'entrée
"attnsleep" - pas de nouvelle logique d'architecture à tester ici (déjà couvert par
test_attnsleep_model.py).
"""

import torch

from sleep_rem.models.attnsleep.model import AttnSleep, make_attnsleep
from sleep_rem.models.registry import REGISTRY


def test_registry_contains_attnsleep() -> None:
    assert "attnsleep" in REGISTRY
    assert REGISTRY["attnsleep"] is make_attnsleep


def test_make_attnsleep_returns_attnsleep_instance_with_right_in_channels() -> None:
    """make_attnsleep(in_channels) doit construire un AttnSleep "frais" qui respecte
    bien le in_channels demandé - vérifié indirectement via un forward pass, plutôt
    que d'inspecter les poids internes."""
    model = REGISTRY["attnsleep"](in_channels=2)

    assert isinstance(model, AttnSleep)

    x = torch.randn(4, 2, 3000)
    logits = model(x)
    assert logits.shape == (4, 2)


def test_make_attnsleep_returns_a_fresh_untrained_model_each_call() -> None:
    """2 appels de la factory ne doivent PAS partager les mêmes poids (ce serait le
    cas si la factory retournait une instance partagée au lieu d'en construire une
    nouvelle à chaque appel) - utile par exemple pour comparer plusieurs seeds sans
    avoir à réinitialiser manuellement un modèle existant."""
    model_a = REGISTRY["attnsleep"](in_channels=3)
    model_b = REGISTRY["attnsleep"](in_channels=3)

    assert model_a is not model_b
    some_param_name = next(iter(dict(model_a.named_parameters())))
    assert not torch.equal(
        dict(model_a.named_parameters())[some_param_name],
        dict(model_b.named_parameters())[some_param_name],
    )