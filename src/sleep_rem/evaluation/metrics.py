"""Metrics computed per (channel config, population): macro-F1, REM P/R/F1, kappa, confusion matrix, accuracy.

TODO (Jalon 3, needed by whoever lands a model first — likely Personne A with the
classical baseline, to validate this end-to-end before cnn1d/attnsleep exist):
- compute_metrics(y_true, y_pred) -> dict with macro_f1 (sklearn.metrics.f1_score,
  average="macro"), rem_precision/rem_recall/rem_f1 (class label 1 only),
  kappa (sklearn.metrics.cohen_kappa_score), accuracy, confusion_matrix
  (as a nested list, JSON-friendly).
- Also compute a trivial majority-class-predictor baseline once per population —
  every real model's macro-F1 should clearly beat this floor (verification step).
"""
