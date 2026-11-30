from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier

"""Classical baseline: StandardScaler + LogisticRegression/RandomForest.

TODO (Jalon 3 — Personne A):
- make_logreg(in_channels) -> sklearn.pipeline.Pipeline([StandardScaler(), LogisticRegression(class_weight="balanced")])
- make_random_forest(in_channels) -> same pattern with RandomForestClassifier(class_weight="balanced")
Interface: .fit(X, y) / .predict(X) / .predict_proba(X) on a 2D feature matrix
(see features/classical_features.py for X construction).

`in_channels` is accepted but IGNORED by both factories, required only for a
uniform call signature across every models/registry.py entry (see that file's
docstring for the full convention, decided 2026-11-19).
"""


def make_logreg(in_channels: int):
    """Factory for a classical LogisticRegression baseline model."""


    return Pipeline(
        [
            ("scaler", StandardScaler()),
            ("logreg", LogisticRegression(class_weight="balanced")),
        ]
    )

def make_random_forest(in_channels: int):
    """Factory for a classical RandomForestClassifier baseline model."""

    return Pipeline(
        [
            ("scaler", StandardScaler()),
            ("rf", RandomForestClassifier(class_weight="balanced")),
        ]
    )