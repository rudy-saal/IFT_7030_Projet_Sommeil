"""Classical baseline: StandardScaler + LogisticRegression/RandomForest.

TODO (Jalon 3 — Personne A):
- make_logreg() -> sklearn.pipeline.Pipeline([StandardScaler(), LogisticRegression(class_weight="balanced")])
- make_random_forest() -> same pattern with RandomForestClassifier(class_weight="balanced")
Interface: .fit(X, y) / .predict(X) / .predict_proba(X) on a 2D feature matrix
(see features/classical_features.py for X construction).
"""
