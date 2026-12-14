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


def make_logreg(in_channels: int, random_state: int | None = None):
    """
    Factory for a classical LogisticRegression baseline model.
    `random_state`: ajouté pour la répétition multi-seed (voir
    scripts/14_multi_seed_grid.py), défaut `None` -> comportement inchangé.
    N'a en pratique AUCUN effet pour le solveur par défaut ('lbfgs', pas de
    randomness pour une régression logistique binaire), gardé pour une
    signature uniforme avec make_random_forest/make_xgboost.
    """

    return Pipeline(
        [
            ("scaler", StandardScaler()),
            ("logreg", LogisticRegression(class_weight="balanced", random_state=random_state)),
        ]
    )

def make_random_forest(in_channels: int, random_state: int | None = None):
    """
    Factory for a classical RandomForestClassifier baseline model.
    `random_state`: Ajouté pour la répétition multi-seed (voir le script
    scripts/14_multi_seed_grid.py), défaut `None` -> comportement inchangé
    """

    return Pipeline(
        [
            ("scaler", StandardScaler()),
            ("rf", RandomForestClassifier(class_weight="balanced", random_state=random_state)),
        ]
    )