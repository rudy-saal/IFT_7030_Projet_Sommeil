"""XGBoost on the same classical features as models/classical.py (near-free addition).

TODO (Jalon 3 — Personne A):
- make_xgboost() -> xgboost.XGBClassifier(scale_pos_weight=<inverse REM frequency>, ...)
Same .fit/.predict interface as classical.py — reuses features/classical_features.py.
"""
