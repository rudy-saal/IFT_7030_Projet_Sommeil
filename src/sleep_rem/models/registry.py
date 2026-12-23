"""Mappe un nom de `configs/model/*.yaml` à une factory qui CONSTRUIT le modèle
correspondant (mais ne l'entraîne jamais, voir le point 2 plus bas pour le pourquoi)

Convention figée ici le 2026-11-19 (en réponse au point 11 de la review de code de
Mathieu, discutée en équipe), à suivre par les 3 pistes (Rudy : classique/XGBoost,
Mathieu : harnais d'entraînement + CNN1D, Louis : AttnSleep) pour que
`scripts/run_experiment.py` puisse appeler N'IMPORTE QUELLE entrée du registre
exactement de la même façon, peu importe la famille de modèle derrière

1. SIGNATURE UNIFORME: chaque factory a la signature `factory(in_channels: int)` et
   retourne le modèle/estimateur prêt à entraîner (jamais déjà entraîné).

   - **Modèles PyTorch** (`cnn1d`, `attnsleep`) : `in_channels` fixe la forme
     d'entrée du modèle (1 pour `eog_only`, 2 pour `eeg_only`, 3 pour `eeg_eog`, voir
     `CHANNEL_CONFIGS` dans `config.py`). La factory retourne un `nn.Module` déjà
     instancié (poids initialisés aléatoirement, PAS encore déplacé sur un device ni
     entraîné), prêt à être passé directement à
     `training/train.py::train_torch_model(model, ...)`. Contrat d'interface commun
     (déjà respecté par `AttnSleep`, voir `attnsleep/model.py`) : `forward(x)` avec
     `x` de forme `(batch, in_channels, 3000)` -> sortie `(batch, 2)`, des **logits
     bruts** (pas de softmax interne, la fonction de perte s'en charge).
   - **Modèles classiques/XGBoost** (`classical_lr`, `classical_rf`, `xgboost`) :
     `in_channels` est accepté mais **ignoré**, ces modèles consomment une matrice
     de features 2D construite par `features/classical_features.py`, pas le signal
     brut canal par canal. On garde quand même ce paramètre dans la signature
     uniquement pour que `scripts/run_experiment.py` puisse appeler chaque entrée du
     registre de la même façon, sans avoir besoin de savoir à l'avance à quelle
     famille appartient un nom de modèle donné. L'estimateur retourné suit
     l'interface scikit-learn standard : `.fit(X, y)` / `.predict(X)` /
     `.predict_proba(X)`.

2. CONSTRUCTION SÉPARÉE DE L'ENTRAÎNEMENT (suggestion de Mathieu) : une factory ne
   fait QUE construire le modèle (appelle son constructeur), elle ne lui fait jamais
   voir de données ni ne lance de boucle d'entraînement elle-même. Ça permet de
   tester `train_torch_model()` indépendamment du registre (avec n'importe quel
   `nn.Module` factice, voir ses propres tests prévus), et de ré-instancier un
   modèle "frais" facilement (ex. pour comparer plusieurs seeds) sans rien dupliquer.

Exemple d'utilisation prévu dans `scripts/run_experiment.py` :
    model = REGISTRY[model_name](in_channels)
    # Modèle PyTorch :
    history = train_torch_model(model, train_loader, val_loader, ...)
    # Modèle classique/XGBoost :
    model.fit(X_train, y_train)

Ajouter un modèle plus tard ne devrait demander qu'un nouveau fichier (qui expose sa
propre factory `make_xxx(in_channels)`) + une entrée ici, rien d'autre dans
`scripts/run_experiment.py` ne devrait avoir besoin de changer.

TODO (Jalon 3) : Rudy/Mathieu ajoutent leur propre entrée une fois leur modèle prêt,
en suivant exactement le même patron que "attnsleep" ci-dessous, par exemple :
    from .classical import make_logreg, make_random_forest
    from .xgboost_model import make_xgboost
    from .cnn1d import make_cnn1d

    REGISTRY["classical_lr"] = make_logreg
    REGISTRY["classical_rf"] = make_random_forest
    REGISTRY["xgboost"] = make_xgboost
    REGISTRY["cnn1d"] = make_cnn1d
"""

from sleep_rem.models.attnsleep.model import make_attnsleep
from sleep_rem.models.cnn1d import make_cnn1d
from sleep_rem.models.classical import make_logreg, make_random_forest
from sleep_rem.models.mamba_sleep import make_mamba_sleep
from sleep_rem.models.tinysleepnet import make_tinysleepnet
from sleep_rem.models.xgboost_model import make_xgboost

REGISTRY: dict = {
    "attnsleep": make_attnsleep,
    "cnn1d": make_cnn1d,
    "classical_lr": make_logreg,
    "classical_rf": make_random_forest,
    "xgboost": make_xgboost,
    # TinySleepNet: voir src/sleep_rem/models/tinysleepnet.py, SEUL modèle du
    # registre dont le contrat forward() diffère (séquences avec état caché
    # persistant, pas un batch plat d'époques indépendantes), entraîné/évalué
    # via scripts/12_train_tinysleepnet.py, PAS run_experiment.py.
    "tinysleepnet": make_tinysleepnet,
    # Mamba: voir src/sleep_rem/models/mamba_sleep.py, contrat forward() encore
    # différent (une NUIT ENTIÈRE à la fois, pas un batch i.i.d. d'époques),
    # Linux/WSL2 uniquement (mamba_ssm, noyaux CUDA, pas de support Windows),
    # import différé donc l'entrée du registre reste utilisable côté Windows
    # tant qu'on n'instancie pas réellement le modèle, entraîné/évalué via
    # scripts/13_train_mamba_sleep.py, PAS run_experiment.py
    "mamba": make_mamba_sleep,
}

