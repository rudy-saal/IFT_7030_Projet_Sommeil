"""Tests for src/sleep_rem/models/attnsleep/tce.py.

Tensors factices uniquement. Important:
On teste la causalité de CausalConv1d de facon isolé
(c'est la seule partie du module qui est réellement causale par construction),
PAS du bloc TCE complet, puisque l'attention qui suit les convolutions causales reste volontairement bidirectionnelle
(voir le docstring du module pour voir pourquoi: On encode une époque de 30s en entier
d'un coup, pas une séquence à générer position par position)
"""

import torch

from sleep_rem.models.attnsleep.tce import TCE, CausalConv1d, EncoderLayer, MultiHeadedAttention


def test_causal_conv1d_output_at_t_is_unaffected_by_future_inputs() -> None:
    """LE test de causalité qui compte vraiment dans ce fichier:
    On construit 2 séquences identiques sauf sur leur deuxième moitié (le "futur" par
    rapport au début), la sortie sur la PREMIÈRE moitié doit être rigoureusement
    identique dans les 2 cas, sinon la convolution "triche" car elle regarderait le futur
    """
    conv = CausalConv1d(channels=3, kernel_size=7)

    seq_a = torch.randn(2, 3, 30)
    seq_b = seq_a.clone()
    seq_b[:, :, 15:] = torch.randn(2, 3, 15) # change seulement la 2e moitié (le "futur")

    out_a = conv(seq_a)
    out_b = conv(seq_b)

    assert torch.allclose(out_a[:, :, :15], out_b[:, :, :15])
    # Vérification complémentaire: La 2e moitié, elle, DOIT différer (sinon le
    # test précédent serait vrai mais trivial parce que la conv ignorerait tout)
    assert not torch.allclose(out_a[:, :, 15:], out_b[:, :, 15:])


def test_causal_conv1d_preserves_sequence_length() -> None:
    conv = CausalConv1d(channels=4, kernel_size=7)
    x = torch.randn(2, 4, 50)

    assert conv(x).shape == x.shape


def test_multi_headed_attention_output_shape() -> None:
    attn = MultiHeadedAttention(num_heads=5, d_model=80)
    x = torch.randn(3, 80, 80)  # (batch, seq_len, d_model) - ici les deux valent 80

    assert attn(x).shape == x.shape


def test_multi_headed_attention_raises_if_d_model_not_divisible_by_heads() -> None:
    try:
        MultiHeadedAttention(num_heads=7, d_model=80)  # 80 / 7 n'est pas entier
    except ValueError:
        pass
    else:
        raise AssertionError("MultiHeadedAttention aurait dû lever une ValueError")


def test_encoder_layer_output_shape() -> None:
    layer = EncoderLayer(d_model=80, num_heads=5, d_ff=160)
    x = torch.randn(2, 80, 80)

    assert layer(x).shape == x.shape


def test_tce_output_shape_matches_afr_output() -> None:
    """La sortie d'AFR, (batch, 80, 80) en convention "canaux d'abord", doit
    ressortir du TCE avec la même forme numériquem, mais conceptuellement
    transposée vers (batch, seq_len, d_model), et prête pour le pooling (model.py)"""
    tce = TCE(d_model=80, num_heads=5)
    afr_output = torch.randn(4, 80, 80)

    output = tce(afr_output)

    assert output.shape == (4, 80, 80)


def test_tce_matches_configured_hyperparameters() -> None:
    """Vérifie que les valeurs par défaut correspondent bien à
    configs/model/attnsleep.yaml (num_heads=5, d_model=80), une dérive
    accidentelle de ces valeurs pourrait casser silently la compatibilité avec la sortie d'AFR
    """
    tce = TCE()

    first_layer = tce.layers[0]
    assert first_layer.self_attn.num_heads == 5
    assert first_layer.self_attn.d_k == 16  # 80 / 5


def test_tce_output_requires_grad_for_backprop() -> None:
    tce = TCE(d_model=80, num_heads=5)
    x = torch.randn(2, 80, 80, requires_grad=True)

    output = tce(x)
    output.sum().backward()

    assert x.grad is not None
