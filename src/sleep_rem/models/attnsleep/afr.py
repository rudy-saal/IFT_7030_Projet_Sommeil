"""AFR (Adaptive Feature Recalibration): squeeze-and-excitation residual block.

TODO (Jalon 3 — Personne C):
- class AFRBlock(nn.Module): operates on MRCNN's output *feature* channels
  (channel-wise attention over learned feature maps — not to be confused with the
  EEG/EOG signal "channels" used elsewhere in this project; worth a comment in the
  real implementation to avoid confusing the two uses of "channel").
"""
