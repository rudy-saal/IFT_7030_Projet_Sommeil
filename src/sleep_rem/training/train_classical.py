"""Fit path for sklearn/XGBoost models (no GPU loop needed).

TODO (Jalon 3 — Personne A): fit_classical(model, X_train, y_train) -> fitted model.
Much simpler than training/train.py — no epochs/batches, just .fit().
"""


def fit_classical(model, X_train, y_train):
    """Fit a classical ML model (e.g., sklearn or XGBoost) to the training data.

    Args:
        model: Instantiated classical ML model (e.g., sklearn or XGBoost).
        X_train: Training features (numpy array or pandas DataFrame).
        y_train: Training labels (numpy array or pandas Series).

    Returns:
        Fitted model.
    """
    model.fit(X_train, y_train)
    return model