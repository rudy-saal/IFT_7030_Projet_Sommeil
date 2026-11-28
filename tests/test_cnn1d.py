"""Unit tests for the lightweight CNN1D sleep classifier."""

import pytest
import torch
from torch import nn

from sleep_rem.models.cnn1d import SimpleSleepCNN, make_cnn1d
from torch.utils.data import DataLoader, TensorDataset
from sleep_rem.training.train import train_torch_model


@pytest.mark.parametrize("in_channels", [1, 2, 3])
def test_cnn1d_forward_shape(in_channels):
    """Check output shape for each supported channel configuration."""
    model = make_cnn1d(in_channels)

    # Two synthetic 30-second epochs sampled at 100 Hz.
    x = torch.randn(2, in_channels, 3000)

    logits = model(x)

    assert isinstance(model, SimpleSleepCNN)
    assert logits.shape == (2, 2)
    assert torch.isfinite(logits).all()


@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_cnn1d_optimizer_step(device):
    """Verify gradients and parameter updates on CPU and CUDA."""
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA is not available")

    torch.manual_seed(42)

    model = make_cnn1d(in_channels=3).to(device)

    # A small synthetic batch with binary labels.
    x = torch.randn(4, 3, 3000, device=device)
    y = torch.tensor([0, 1, 0, 1], device=device)

    loss_fn = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)

    # Save the initial weights of the first convolution.
    initial_weights = model.features[0].weight.detach().clone()

    optimizer.zero_grad()

    logits = model(x)
    loss = loss_fn(logits, y)

    assert torch.isfinite(loss)

    # Backpropagation must produce valid gradients.
    loss.backward()

    gradients = [
        parameter.grad
        for parameter in model.parameters()
        if parameter.requires_grad
    ]

    assert all(grad is not None for grad in gradients)
    assert all(torch.isfinite(grad).all() for grad in gradients)

    # The optimizer must actually update the model parameters.
    optimizer.step()

    updated_weights = model.features[0].weight.detach()

    assert not torch.equal(initial_weights, updated_weights)


def test_cnn1d_with_shared_trainer():
    """Verify that CNN1D learns using the shared PyTorch training loop."""
    torch.manual_seed(42)

    def make_synthetic_dataset(n_samples):
        """Build an easily separable binary classification dataset."""
        labels = torch.arange(n_samples, dtype=torch.long) % 2

        signals = 0.05 * torch.randn(n_samples, 3, 3000)

        # Class 1 has a positive offset on the first channel.
        signals[labels == 1, 0, :] += 1.0

        return TensorDataset(signals, labels)

    train_dataset = make_synthetic_dataset(32)
    val_dataset = make_synthetic_dataset(16)

    train_loader = DataLoader(
        train_dataset,
        batch_size=8,
        shuffle=False,
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=8,
        shuffle=False,
    )

    device = "cuda" if torch.cuda.is_available() else "cpu"

    model = make_cnn1d(in_channels=3)

    loss_fn = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)

    history = train_torch_model(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        loss_fn=loss_fn,
        optimizer=optimizer,
        scheduler=None,
        n_epochs=4,
        device=device,
    )

    # The trainer must return complete histories.
    expected_keys = {
        "train_loss",
        "train_accuracy",
        "val_loss",
        "val_accuracy",
    }

    assert set(history.keys()) == expected_keys

    for values in history.values():
        assert len(values) == 4
        assert torch.isfinite(torch.tensor(values)).all()

    # The model should learn the simple synthetic distinction.
    assert history["train_loss"][-1] < history["train_loss"][0]