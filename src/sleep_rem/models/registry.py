"""Maps a configs/model/*.yaml name to a model constructor.

TODO (Jalon 3): populate as each model family lands, e.g.
    from .classical import make_logreg, make_random_forest
    from .xgboost_model import make_xgboost
    from .cnn1d import SimpleSleepCNN
    from .attnsleep.model import AttnSleep

    REGISTRY = {
        "classical_lr": make_logreg,
        "classical_rf": make_random_forest,
        "xgboost": make_xgboost,
        "cnn1d": SimpleSleepCNN,
        "attnsleep": AttnSleep,
    }

Adding a new model later should only require a new file + one entry here — nothing
else in scripts/run_experiment.py should need to change.
"""

REGISTRY: dict = {}
