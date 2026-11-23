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
