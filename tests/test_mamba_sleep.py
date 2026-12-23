"""Tests for src/sleep_rem/models/mamba_sleep.py.

`mamba_ssm` (noyaux CUDA personnalisés) ne s'installe PAS sur Windows (voir
docstring du module et de scripts/13_train_mamba_sleep.py), les tests qui
construisent/utilisent réellement `MambaSleepNet` sont donc marqués
`skipif` quand `mamba_ssm` est absent, pour que la suite reste verte pour
nos utilisateurs Windows.
Le front-end spectrogramme (`epochs_to_spectrogram_sequence`),
lui, n'a AUCUNE dépendance à `mamba_ssm` (juste `torch.fft`) et tourne
normalement partout - ce sont ces tests qui couvrent la correction du
prétraitement, indépendamment de la plateforme.
"""

import math

import numpy as np
import pytest
import torch

from sleep_rem.config import EPOCH_LEN, EPOCH_SEC, FS_HZ
from sleep_rem.models.mamba_sleep import (
    N_FREQ_BINS,
    N_WINDOWS_PER_EPOCH,
    epochs_to_spectrogram_sequence,
)

try:
    import mamba_ssm  # noqa: F401

    MAMBA_AVAILABLE = True
except ImportError:
    MAMBA_AVAILABLE = False

requires_mamba = pytest.mark.skipif(
    not MAMBA_AVAILABLE,
    reason="mamba_ssm non installé (Linux/WSL2 uniquement, voir scripts/13_train_mamba_sleep.py)",
)


def test_spectrogram_constants_match_config():
    """
    30 fenêtres de 1s par époque de 30s, 51 bins de fréquence (rfft d'une
    fenêtre réelle de 100 points à 100Hz, résolution 1Hz, 0-50Hz inclus)
    """
    assert N_WINDOWS_PER_EPOCH == EPOCH_SEC == 30
    assert N_FREQ_BINS == FS_HZ // 2 + 1 == 51


def test_epochs_to_spectrogram_sequence_shape():
    in_channels = 3
    n_epochs = 4
    signals = torch.randn(n_epochs, in_channels, EPOCH_LEN)

    features = epochs_to_spectrogram_sequence(signals)

    assert features.shape == (n_epochs * N_WINDOWS_PER_EPOCH, in_channels * N_FREQ_BINS)
    assert torch.isfinite(features).all()


def test_epochs_to_spectrogram_sequence_detects_known_frequency():
    """
    Vérification de correction PRÉCISE du front-end: Un ton pur à 10Hz
    (signal connu, pas aléatoire) doit produire un pic de magnitude au bin de
    fréquence 10 (résolution 1Hz), nettement plus haut que les autres bins,
    pour CHACUNE des 30 fenêtres d'1s de l'époque
    """
    in_channels = 1
    n_epochs = 1
    t = torch.arange(EPOCH_LEN, dtype=torch.float32) / FS_HZ
    tone_10hz = torch.sin(2 * math.pi * 10.0 * t)
    signals = tone_10hz.reshape(1, 1, EPOCH_LEN)

    features = epochs_to_spectrogram_sequence(signals)  # (30, 51)

    assert features.shape == (N_WINDOWS_PER_EPOCH, N_FREQ_BINS)
    peak_bins = features.argmax(dim=-1)
    assert torch.all(peak_bins == 10)
    # Le pic doit dominer les bins voisins (marge volontairement modeste:
    # Le test cherche à confirmer QUE le bin 10 est bien le max, pas à fixer une
    # marge exacte qui dépendrait de détails de fenêtrage/normalisation).
    for window in features:
        assert window[10] > window[9] + 0.5
        assert window[10] > window[11] + 0.5


def test_epochs_to_spectrogram_sequence_preserves_channel_order():
    """
    2 canaux à des fréquences DIFFÉRENTES et connues (5Hz, 20Hz): Vérifie
    que les bins concaténés par fenêtre respectent bien l'ordre des canaux
    d'entrée (canal 0 en premier dans les 51 premiers bins, canal 1 ensuite),
    pas un ordre mélangé
    """
    t = torch.arange(EPOCH_LEN, dtype=torch.float32) / FS_HZ
    channel_0 = torch.sin(2 * math.pi * 5.0 * t)
    channel_1 = torch.sin(2 * math.pi * 20.0 * t)
    signals = torch.stack([channel_0, channel_1], dim=0).unsqueeze(0)  # (1, 2, 3000)

    features = epochs_to_spectrogram_sequence(signals)  # (30, 2*51)

    bins_channel_0 = features[:, :N_FREQ_BINS]
    bins_channel_1 = features[:, N_FREQ_BINS:]
    assert torch.all(bins_channel_0.argmax(dim=-1) == 5)
    assert torch.all(bins_channel_1.argmax(dim=-1) == 20)


@requires_mamba
@pytest.mark.parametrize("in_channels", [1, 2, 3])
def test_mamba_sleep_net_forward_shape(in_channels):
    """
    Vérifie la forme de sortie pour chaque configuration de canaux
    supportée.
    `forward()` prend directement une "nuit" (ici simulée par
    `n_epochs` époques consécutives) - voir docstring du module
    """
    from sleep_rem.models.mamba_sleep import N_CLASSES, make_mamba_sleep

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = make_mamba_sleep(in_channels).to(device)
    n_epochs = 6

    x = torch.randn(n_epochs, in_channels, EPOCH_LEN, device=device)
    logits = model(x)

    assert logits.shape == (n_epochs, N_CLASSES)
    assert torch.isfinite(logits).all()


@requires_mamba
def test_mamba_sleep_net_optimizer_step():
    """
    Vérifie que les gradients circulent et que l'optimiseur met bien à jour
    les poids, même structure que test_tinysleepnet.py::test_tinysleepnet_optimizer_step
    """
    from sleep_rem.models.mamba_sleep import make_mamba_sleep

    device = "cuda" if torch.cuda.is_available() else "cpu"
    torch.manual_seed(42)
    model = make_mamba_sleep(in_channels=3).to(device)
    n_epochs = 6

    x = torch.randn(n_epochs, 3, EPOCH_LEN, device=device)
    y = torch.randint(0, 2, (n_epochs,), device=device)

    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    initial_weights = next(model.input_mlp.parameters()).detach().clone()

    optimizer.zero_grad()
    logits = model(x)
    loss = torch.nn.functional.cross_entropy(logits, y)
    assert torch.isfinite(loss)

    loss.backward()
    gradients = [p.grad for p in model.parameters() if p.requires_grad]
    assert all(g is not None for g in gradients)
    assert all(torch.isfinite(g).all() for g in gradients)

    optimizer.step()
    updated_weights = next(model.input_mlp.parameters()).detach()
    assert not torch.equal(initial_weights, updated_weights)


@requires_mamba
def test_make_mamba_sleep_returns_a_fresh_untrained_model_each_call():
    """
    2 appels de la factory ne doivent pas partager les mêmes poids, même
    test que test_tinysleepnet.py::test_make_tinysleepnet_returns_a_fresh_untrained_model_each_call
    """
    from sleep_rem.models.mamba_sleep import make_mamba_sleep

    model_a = make_mamba_sleep(in_channels=3)
    model_b = make_mamba_sleep(in_channels=3)

    assert model_a is not model_b
    some_param_name = next(iter(dict(model_a.named_parameters())))
    assert not torch.equal(
        dict(model_a.named_parameters())[some_param_name],
        dict(model_b.named_parameters())[some_param_name],
    )


def test_registry_contains_mamba():
    """
    L'entrée du registre doit exister et rester IMPORTABLE même sans
    mamba_ssm installé (import différé, voir _import_mamba()), ce test tourne
    donc SANS skip, y compris sur Windows
    """
    from sleep_rem.models.mamba_sleep import make_mamba_sleep
    from sleep_rem.models.registry import REGISTRY

    assert "mamba" in REGISTRY
    assert REGISTRY["mamba"] is make_mamba_sleep


def test_make_mamba_sleep_raises_clear_error_without_mamba_ssm(monkeypatch):
    """
    Si `mamba_ssm` est absent, construire le modèle doit lever une erreur
    claire (pas un `ModuleNotFoundError` nu), simulé ici en masquant le
    module même si `mamba_ssm` est réellement installé sur cette machine,
    pour que ce test tourne partout (y compris en CI Linux)
    """
    import builtins

    real_import = builtins.__import__

    def fake_import(name, *args, **kwargs):
        if name == "mamba_ssm":
            raise ImportError("simulated missing mamba_ssm")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", fake_import)

    from sleep_rem.models.mamba_sleep import make_mamba_sleep

    with pytest.raises(ImportError, match="mamba_ssm"):
        make_mamba_sleep(in_channels=3)
