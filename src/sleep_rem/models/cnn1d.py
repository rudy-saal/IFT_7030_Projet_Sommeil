"""Lightweight 1D-CNN on the raw epoch signal (simplified DeepSleepNet-style).

TODO (Jalon 3 — Personne B, build and validate this FIRST so training/train.py can
be tested against something simple before AttnSleep is wired in):
- class SimpleSleepCNN(nn.Module): a handful of
  Conv1d -> BatchNorm1d -> ReLU -> MaxPool1d blocks reducing EPOCH_LEN (3000) down
  to a small feature map, then global average pool, then a small FC head to 2 logits.
  `in_channels` passed at construction (1 for eog_only, 2 for eeg_only, 3 for eeg_eog).
Interface: forward(x) where x is (batch, in_channels, 3000) -> logits (batch, 2).

Also add a thin factory `make_cnn1d(in_channels) -> SimpleSleepCNN(in_channels)` for
models/registry.py (see that file's docstring for the full convention, decided
2026-11-19), registry.py calls every entry the same way, so the factory itself
(not SimpleSleepCNN directly) is what goes in REGISTRY.
"""


"""Lightweight 1D-CNN for binary REM sleep classification.

The model processes raw 30-second EEG/EOG epochs sampled at 100 Hz.
Input: (batch_size, in_channels, 3000)
Output: (batch_size, 2) raw logits.
"""

import torch
from torch import nn


class SimpleSleepCNN(nn.Module):
    """Small 1D convolutional network for REM vs non-REM classification."""

    def __init__(self, in_channels: int) -> None:
        super().__init__()

        # Extract temporal features from the raw EEG/EOG signals.
        self.features = nn.Sequential(
            nn.Conv1d(in_channels, 16, kernel_size=7, padding=3),
            nn.BatchNorm1d(16),
            nn.ReLU(),
            nn.MaxPool1d(kernel_size=4),

            nn.Conv1d(16, 32, kernel_size=5, padding=2),
            nn.BatchNorm1d(32),
            nn.ReLU(),
            nn.MaxPool1d(kernel_size=4),

            nn.Conv1d(32, 64, kernel_size=3, padding=1),
            nn.BatchNorm1d(64),
            nn.ReLU(),
            nn.MaxPool1d(kernel_size=4),
        )

        # Reduce the temporal dimension to one value per feature map.
        self.global_pool = nn.AdaptiveAvgPool1d(1)

        # Produce two raw logits, one for each class.
        self.classifier = nn.Linear(64, 2)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Return logits with shape (batch_size, 2)."""
        x = self.features(x)
        x = self.global_pool(x)
        x = x.squeeze(-1)
        return self.classifier(x)


def make_cnn1d(in_channels: int) -> SimpleSleepCNN:
    """Create an untrained CNN1D model for the shared model registry."""
    return SimpleSleepCNN(in_channels=in_channels)