"""Tests for src/sleep_rem/models/tinysleepnet.py.

Contrairement à test_cnn1d.py/test_attnsleep_model.py (modèles qui classifient
chaque époque indépendamment, contrat `forward(x) -> logits`), TinySleepNet a un
contrat différent (`forward(x, state) -> logits, new_state`, voir docstring du
module), ces tests couvrent spécifiquement ce qui est propre à cette
architecture: L'état persistant du LSTM à travers des chunks consécutifs
(rétropropagation tronquée dans le temps), et le padding "SAME" façon
TensorFlow qui n'a pas d'équivalent natif dans PyTorch
"""

import pytest
import torch
from torch import nn

from sleep_rem.models.registry import REGISTRY
from sleep_rem.models.tinysleepnet import (
    LSTM_HIDDEN_SIZE,
    N_CLASSES,
    PeepholeLSTM,
    PeepholeLSTMCell,
    TinySleepNet,
    TinySleepNetCNN,
    _same_pad_1d,
    make_tinysleepnet,
)


@pytest.mark.parametrize("in_channels", [1, 2, 3])
def test_tinysleepnet_forward_shape(in_channels):
    """
    Vérifie la forme de sortie pour chaque configuration de canaux
    supportée (1=EOG seul, 2=EEG seul, 3=EEG+EOG, voir CHANNEL_CONFIGS).
    """
    model = make_tinysleepnet(in_channels)
    batch_size, seq_length = 4, 20

    x = torch.randn(batch_size, seq_length, in_channels, 3000)
    state = model.zero_state(batch_size, "cpu")

    logits, new_state = model(x, state)

    assert isinstance(model, TinySleepNet)
    assert logits.shape == (batch_size, seq_length, N_CLASSES)
    assert torch.isfinite(logits).all()
    assert new_state[0].shape == (batch_size, LSTM_HIDDEN_SIZE)
    assert new_state[1].shape == (batch_size, LSTM_HIDDEN_SIZE)
    assert torch.isfinite(new_state[0]).all()
    assert torch.isfinite(new_state[1]).all()


def test_tinysleepnet_optimizer_step():
    """
    Vérifie que les gradients circulent et que l'optimiseur met bien à jour
    les poids, meme structure que test_cnn1d.py::test_cnn1d_optimizer_step,
    mais avec le contrat d'appel (x, state) propre à TinySleepNet.
    """
    torch.manual_seed(42)
    model = make_tinysleepnet(in_channels=3)
    batch_size, seq_length = 2, 20

    x = torch.randn(batch_size, seq_length, 3, 3000)
    y = torch.randint(0, 2, (batch_size, seq_length))
    state = model.zero_state(batch_size, "cpu")

    loss_fn = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)

    initial_weights = model.cnn.conv1.conv.weight.detach().clone()

    optimizer.zero_grad()
    logits, _ = model(x, state)
    loss = loss_fn(logits.reshape(-1, N_CLASSES), y.reshape(-1))

    assert torch.isfinite(loss)

    loss.backward()
    gradients = [p.grad for p in model.parameters() if p.requires_grad]
    assert all(g is not None for g in gradients)
    assert all(torch.isfinite(g).all() for g in gradients)

    optimizer.step()
    updated_weights = model.cnn.conv1.conv.weight.detach()
    assert not torch.equal(initial_weights, updated_weights)


def test_make_tinysleepnet_returns_a_fresh_untrained_model_each_call():
    """
    2 appels de la factory ne doivent pas partager les mêmes poids, meme
    test que test_registry.py::test_make_attnsleep_returns_a_fresh_untrained_model_each_call,
    utile par exemple pour comparer plusieurs seeds sans réinitialisation manuelle.
    """
    model_a = make_tinysleepnet(in_channels=3)
    model_b = make_tinysleepnet(in_channels=3)

    assert model_a is not model_b
    some_param_name = next(iter(dict(model_a.named_parameters())))
    assert not torch.equal(
        dict(model_a.named_parameters())[some_param_name],
        dict(model_b.named_parameters())[some_param_name],
    )


def test_registry_contains_tinysleepnet():
    assert "tinysleepnet" in REGISTRY
    assert REGISTRY["tinysleepnet"] is make_tinysleepnet


def test_same_pad_1d_matches_tensorflow_same_convention():
    """
    `_same_pad_1d` doit reproduire EXACTEMENT le padding "SAME" de
    TensorFlow (utilisé par l'implémentation originale, voir nn.py::conv1d
    dans le dépôt officiel), PyTorch n'a pas cette option nativement pour un
    stride > 1

    Cas réel du 1er conv de TinySleepNetCNN: 3000 points, noyau
    50, stride 6 (voir CNN_FIRST_FILTER_SIZE/CNN_FIRST_STRIDE).
    """
    pad_left, pad_right = _same_pad_1d(input_len=3000, kernel_size=50, stride=6)

    # output_len = ceil(3000/6) = 500
    # pad_total = max((500-1)*6 + 50 - 3000, 0) = max(2994+50-3000, 0) = 44
    # pad_left = 22, pad_right = 22 (pair, se répartit également)
    assert (pad_left, pad_right) == (22, 22)


def test_same_pad_1d_puts_extra_padding_on_the_right_when_odd():
    """
    Convention TensorFlow: Quand le padding total est impair, le surplus
    va à DROITE, jamais à gauche.
    """
    # input_len=10, kernel=4, stride=3 -> output_len=ceil(10/3)=4,
    # pad_total=max((4-1)*3+4-10, 0)=max(9+4-10,0)=3 (impair)
    pad_left, pad_right = _same_pad_1d(input_len=10, kernel_size=4, stride=3)

    assert pad_left == 1
    assert pad_right == 2


def test_tinysleepnet_cnn_output_dim_matches_manual_trace():
    """
    Trace manuelle de la forme en sortie du CNN (une seule branche,
    contrairement au MRCNN à 2 branches d'AttnSleep):
    3000 -> conv(k=50,s=6) -> 500 -> maxpool(8) -> 63 -> 3x conv(k=8,s=1) -> 63 -> maxpool(4) -> 16,
    donc 128 canaux x 16 = 2048 features par époque.
    """
    cnn = TinySleepNetCNN(in_channels=3, input_len=3000)

    assert cnn.output_dim == 2048

    x = torch.randn(5, 3, 3000)
    features = cnn(x)
    assert features.shape == (5, 2048)


def test_peephole_lstm_output_depends_on_input():
    """Garde-fou de bon sens : 2 séquences d'entrée différentes doivent
    produire des sorties différentes (une cellule qui ignorerait `x` et ne
    dépendrait que de l'état serait un bug silencieux facile à introduire)."""
    torch.manual_seed(0)
    lstm = PeepholeLSTM(input_size=16, hidden_size=8)
    state = lstm.zero_state(batch_size=2, device="cpu")

    x_a = torch.randn(2, 5, 16)
    x_b = torch.randn(2, 5, 16)

    out_a, _ = lstm(x_a, state)
    out_b, _ = lstm(x_b, state)

    assert not torch.allclose(out_a, out_b)


def test_peephole_lstm_chunked_matches_single_pass():
    """
    Test de correctness CENTRAL pour l'entraînement séquentiel
    (scripts/12_train_tinysleepnet.py):
    Dérouler une séquence de 40 pas EN UN SEUL appel doit donner EXACTEMENT le même résultat que
    la dérouler en 2 chunks de 20, à condition de bien transmettre l'état final du 1er chunk
    comme état initial du 2e (rétropropagation tronquée dans le temps).
    Si ce test échoue, la logique de "transmission d'état entre chunks" du script
    d'entraînement serait mathematiquement incorrecte.
    """
    torch.manual_seed(0)
    lstm = PeepholeLSTM(input_size=16, hidden_size=8)
    batch_size = 3

    x = torch.randn(batch_size, 40, 16)
    zero_state = lstm.zero_state(batch_size, "cpu")

    with torch.no_grad():
        full_out, full_state = lstm(x, zero_state)

        chunk1_out, chunk1_state = lstm(x[:, :20], zero_state)
        chunk2_out, chunk2_state = lstm(x[:, 20:], chunk1_state)
        chunked_out = torch.cat([chunk1_out, chunk2_out], dim=1)

    assert torch.allclose(full_out, chunked_out, atol=1e-6)
    assert torch.allclose(full_state[0], chunk2_state[0], atol=1e-6)
    assert torch.allclose(full_state[1], chunk2_state[1], atol=1e-6)


def test_peephole_lstm_cell_zero_state_is_actually_zero():
    lstm = PeepholeLSTM(input_size=4, hidden_size=6)
    h0, c0 = lstm.zero_state(batch_size=3, device="cpu")

    assert h0.shape == (3, 6)
    assert c0.shape == (3, 6)
    assert torch.equal(h0, torch.zeros(3, 6))
    assert torch.equal(c0, torch.zeros(3, 6))


def test_peephole_lstm_cell_is_a_single_step_version_of_peephole_lstm():
    """
    PeepholeLSTM n'est qu'une boucle explicite sur PeepholeLSTMCell (voir la
    docstring du module), vérifie que dérouler la cellule "à la main" sur 3
    pas de temps donne exactement le même résultat que l'appeler via
    PeepholeLSTM.forward().
    """
    torch.manual_seed(0)
    cell = PeepholeLSTMCell(input_size=4, hidden_size=6)
    lstm = PeepholeLSTM.__new__(PeepholeLSTM)  # contourne __init__ pour réutiliser la même cellule
    nn.Module.__init__(lstm)
    lstm.hidden_size = 6
    lstm.cell = cell

    x = torch.randn(2, 3, 4)
    state = lstm.zero_state(2, "cpu")

    manual_outputs = []
    h, c = state
    for t in range(3):
        h, c = cell(x[:, t], (h, c))
        manual_outputs.append(h)
    manual_out = torch.stack(manual_outputs, dim=1)

    lstm_out, lstm_state = lstm(x, state)

    assert torch.allclose(manual_out, lstm_out)
    assert torch.allclose(h, lstm_state[0])
    assert torch.allclose(c, lstm_state[1])
