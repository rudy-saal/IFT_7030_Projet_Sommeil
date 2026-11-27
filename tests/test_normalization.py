"""Tests for src/sleep_rem/data/normalization.py.

Tenseurs/valeurs connues à la main, pas besoin du vrai dataset, juste de vérifier
que les formules de standardisation par canal sont bien implémentées
"""

from pathlib import Path

import numpy as np
import pytest

from sleep_rem.data.normalization import (
    compute_channel_stats,
    load_channel_stats,
    normalize_signals,
    save_channel_stats,
)


def test_compute_channel_stats_on_known_values() -> None:
    """2 canaux, valeurs constantes différentes par canal (0 et 10) sur toutes les
    époques/points temporels, moyenne et écart-type doivent être exacts et
    faciles à vérifier à la main (moyenne = la valeur constante, écart-type = 0)"""
    signals = np.stack(
        [np.full((5, 3000), fill_value=0.0), np.full((5, 3000), fill_value=10.0)], axis=1
    )  # (5 époques, 2 canaux, 3000)

    stats = compute_channel_stats(signals)

    assert stats["mean"] == [0.0, 10.0]
    assert stats["std"] == [0.0, 0.0]


def test_compute_channel_stats_with_real_variance() -> None:
    """Cas avec une vraie variance (pas une constante): On vérifie contre le
    calcul numpy direct plutôt que de refaire l'arithmétique nous-mêmes dans le test"""
    rng = np.random.default_rng(42)
    signals = rng.normal(loc=[5.0, -3.0], scale=[2.0, 0.5], size=(100, 3000, 2)).transpose(0, 2, 1)

    stats = compute_channel_stats(signals)

    assert stats["mean"] == pytest.approx(signals.mean(axis=(0, 2)).tolist())
    assert stats["std"] == pytest.approx(signals.std(axis=(0, 2)).tolist())


def test_save_and_load_channel_stats_round_trip(tmp_path: Path) -> None:
    stats = {"mean": [1.0, 2.0, 3.0], "std": [0.5, 0.6, 0.7]}
    path = tmp_path / "sous_dossier" / "channel_stats.json"  # dossier parent inexistant

    save_channel_stats(stats, path)
    reloaded = load_channel_stats(path)

    assert reloaded == stats


def test_load_channel_stats_raises_clear_error_if_missing(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError, match="preprocess.py"):
        load_channel_stats(tmp_path / "n_existe_pas.json")


def test_normalize_signals_gives_zero_mean_unit_std_on_same_data_used_for_stats() -> None:
    """Propriété centrale de la standardisation: Si on applique les stats SUR LES
    MÊMES données qui ont servi à les calculer, le résultat doit avoir moyenne≈0 et
    écart-type≈1 par canal, exactement le comportement attendu pour SC-train"""
    rng = np.random.default_rng(0)
    signals = rng.normal(loc=[5.0, -3.0, 100.0], scale=[2.0, 0.5, 10.0], size=(50, 3000, 3)).transpose(0, 2, 1)
    stats = compute_channel_stats(signals)

    normalized = normalize_signals(signals, stats, channel_indices=[0, 1, 2])

    assert np.allclose(normalized.mean(axis=(0, 2)), [0.0, 0.0, 0.0], atol=1e-6)
    assert np.allclose(normalized.std(axis=(0, 2)), [1.0, 1.0, 1.0], atol=1e-6)


def test_normalize_signals_selects_correct_channel_indices() -> None:
    """Si `signals` a déjà été découpé à 1 seul canal (ex. eog_only = indice [2]),
    normalize_signals() doit utiliser la stat du canal 2 (`channel_indices=[2]`),
    pas celle du canal 0 par erreur d'alignement d'index"""
    stats = {"mean": [100.0, 200.0, 300.0], "std": [1.0, 1.0, 1.0]}
    # Signal constant à 300 (comme le canal d'indice 2) mais sur une forme
    # "1 seul canal" (déjà découpé, comme le ferait load_epochs_for_records).
    signals = np.full((4, 1, 3000), fill_value=300.0)

    normalized = normalize_signals(signals, stats, channel_indices=[2])

    assert np.allclose(normalized, 0.0)  # (300 - 300) / 1 = 0


def test_normalize_signals_preserves_float32_in_place() -> None:
    """Verify float32 preservation and in-place normalization."""
    signals = np.array(
        [
            [[1.0, 3.0]],
            [[5.0, 7.0]],
        ],
        dtype=np.float32,
    )

    stats = {
        "mean": [4.0],
        "std": [2.0],
    }

    normalized = normalize_signals(signals, stats, channel_indices=[0])

    expected = np.array(
        [
            [[-1.5, -0.5]],
            [[0.5, 1.5]],
        ],
        dtype=np.float32,
    )

    # The output must keep the original dtype and reuse its memory.
    assert normalized.dtype == np.float32
    assert normalized is signals

    # Numerical results must remain correct.
    np.testing.assert_allclose(normalized, expected)
