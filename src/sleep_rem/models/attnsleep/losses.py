"""Loss functions for the binary REM task, replacing AttnSleep's original 3-hyperparameter loss.

TODO (Jalon 3 — Personne C):
- class WeightedCrossEntropy(nn.Module): nn.CrossEntropyLoss(weight=...) with weights
  computed as inverse class frequency from the training split's label distribution
  (REM ~= 20%).
- class FocalLoss(nn.Module): gamma=2.0 default, alternative to try if weighted CE
  underperforms on REM recall specifically.
"""
