"""Tests for the shared PyTorch training loop.

Uses synthetic signals with Sleep-EDF-compatible dimensions (3, 3000).
No real dataset or preprocessing cache is required.
"""

import pytest
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from sleep_rem.training.train import train_torch_model


def make_synthetic_dataset(n_samples, seed):
    """Create an easily separable binary classification dataset.

    Class 0: first channel has a mean near -1.
    Class 1: first channel has a mean near +1.
    Other channels contain random noise.
    """

    generator = torch.Generator().manual_seed(seed)

    # Alternate labels to obtain balanced classes.
    labels = torch.tensor(
        [0, 1] * (n_samples // 2),
        dtype=torch.long,
    )

    signals = 0.05 * torch.randn(
        n_samples, 3, 3000, generator=generator
    )

    # Add a class-dependent offset to the first channel.
    offsets = (2 * labels.float() - 1).unsqueeze(1)
    signals[:, 0, :] += offsets

    return TensorDataset(signals, labels)


@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_train_torch_model_on_synthetic_data(device):
    """Verify that training improves performance on CPU and GPU."""

    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA is not available.")

    torch.manual_seed(42)

    # Create independent training and validation datasets.
    train_dataset = make_synthetic_dataset(64, seed=1)
    val_dataset = make_synthetic_dataset(32, seed=2)

    train_loader = DataLoader(
        train_dataset,
        batch_size=16,
        shuffle=True,
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=16,
        shuffle=False,
    )

    # Minimal model: average each channel, then classify into 2 classes.
    model = nn.Sequential(
        nn.AdaptiveAvgPool1d(1),
        nn.Flatten(),
        nn.Linear(3, 2),
    ).to(device)

    loss_fn = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=0.1)

    # Keep initial parameters to verify that training updates them.
    initial_weights = model[-1].weight.detach().clone()

    history = train_torch_model(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        loss_fn=loss_fn,
        optimizer=optimizer,
        n_epochs=6,
        device=device,
    )

    # Verify the expected training history.
    assert len(history["train_loss"]) == 6
    assert len(history["val_loss"]) == 6

    # Verify that the optimizer actually modified model parameters.
    assert not torch.allclose(
        initial_weights,
        model[-1].weight.detach(),
    )

    # Verify that training loss decreases.
    assert history["train_loss"][-1] < history["train_loss"][0]

    # Verify that the model learned the simple classification task.
    assert history["val_accuracy"][-1] >= 0.95

    # Verify that the model is on the requested device.
    assert next(model.parameters()).device.type == device