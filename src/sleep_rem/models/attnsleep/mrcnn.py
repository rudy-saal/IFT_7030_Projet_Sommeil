"""MRCNN front-end: two parallel conv branches (kernel=400 and kernel=50), 100Hz-calibrated.

TODO (Jalon 3 — Personne C, see doc/ARCHITECTURE.md section 5 for the exact spec):
- class MRCNN(nn.Module): `in_channels` parameter. Two branches, each 3 conv + 2 maxpool,
  BatchNorm, GELU, dropout — large kernel (~400) branch targets delta band, small
  kernel (~50) branch targets alpha/theta. Concatenate branch outputs.
- For eeg_eog (in_channels=3): a single MRCNN with in_channels=3 (first Conv1d mixes
  channels) — do NOT duplicate the MRCNN per signal type, that's the adaptation the
  team already committed to over the original single-channel paper design.
- Testable independently with dummy tensors (batch, in_channels, 3000) before
  training/train.py exists.
"""
