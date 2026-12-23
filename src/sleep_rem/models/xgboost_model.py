import xgboost as xgb

"""XGBoost on the same classical features as models/classical.py (near-free addition).

TODO (Jalon 3 — Personne A):
- make_xgboost(in_channels) -> xgboost.XGBClassifier(scale_pos_weight=<inverse REM frequency>, ...)
Same .fit/.predict interface as classical.py — reuses features/classical_features.py.

`in_channels` is accepted but IGNORED, required only for a uniform call signature
across every models/registry.py entry (see that file's docstring, decided 2026-11-19).
"""


def make_xgboost(in_channels: int, random_state: int | None = None):
    """
    Factory for an XGBoost baseline model.
    `random_state`: ajouté pour la répétition multi-seed (voir
    scripts/14_multi_seed_grid.py), défaut `None` -> comportement inchangé
    """

    return xgb.XGBClassifier(
        scale_pos_weight=1.0,  # Value modified in fit_classical() based on training labels to handle class imbalance
        use_label_encoder=False,
        eval_metric="logloss",
        random_state=random_state,
    )