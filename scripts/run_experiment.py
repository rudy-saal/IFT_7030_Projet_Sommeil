"""Point d'entrée unique pour toute combinaison (modèle x canaux x train-on x eval-on)

Usage :
    python scripts/run_experiment.py --model attnsleep --channels eeg_eog \\
        --train-on sc --eval-on sc,st_placebo,st_temazepam

Compose les 3 configs (`configs/model/*.yaml`, `config.py::CHANNEL_CONFIGS`,
`configs/data/*.yaml`) via `src/sleep_rem/data/composition.py`, construit le modèle
via `src/sleep_rem/models/registry.py`, entraîne (ou charge un checkpoint existant
pour cette EXACTE combinaison modèle/canaux/train-on, voir checkpoint_dir_for() plus
bas), évalue sur chaque `--eval-on`, et ajoute une ligne à
`results/comparison_table.csv` par (modèle, canaux, train-on, eval-on).

Dispatch selon la clé "family" de `configs/model/{model}.yaml`:
  - "torch" (cnn1d, attnsleep): boucle `training/train.py::train_torch_model`
  - "classical" (classical_lr, classical_rf, xgboost): `.fit()` scikit-learn via
    `training/train_classical.py::fit_classical`, sur des features extraites par
    `features/classical_features.py::build_feature_matrix` (pas le signal brut)

Au 2026-11-25, seule la famille "torch" est réellement utilisable de bout en bout
(AttnSleep est fini; CNN1D de Mathieu ne l'est pas encore). La famille "classical"
est câblée contre l'interface déjà figée (voir l'exemple dans le docstring de
composition.py::get_split_arrays), mais `features/classical_features.py` et
`training/train_classical.py` sont encore des stubs TODO (Piste A, à Rudy), cette
branche plantera avec un ImportError explicite tant qu'ils ne sont pas implémentés,
c'est attendu
"""

import json
import pickle
import sys
from copy import deepcopy
from pathlib import Path
import argparse

import pandas as pd
import torch
import yaml
from torch.utils.data import DataLoader

from sleep_rem.config import CHANNEL_CONFIGS, CHANNEL_NAMES
from sleep_rem.data.composition import DEFAULT_CACHE_DIR, DEFAULT_CHANNEL_STATS_PATH, get_split_arrays, get_split_dataset
from sleep_rem.evaluation.metrics import compute_metrics
from sleep_rem.models.attnsleep.losses import WeightedCrossEntropy, compute_class_weights
from sleep_rem.models.registry import REGISTRY
from sleep_rem.training.train import train_torch_model

# Force stdout en UTF-8 sur Windows, voir scripts/preprocess.py pour la même correction
sys.stdout.reconfigure(encoding="utf-8")

REPO_ROOT = Path(__file__).resolve().parents[1]
CONFIGS_DIR = REPO_ROOT / "configs"
RESULTS_DIR = REPO_ROOT / "results"
RUNS_DIR = RESULTS_DIR / "runs"
COMPARISON_TABLE_PATH = RESULTS_DIR / "comparison_table.csv"

# Colonnes scalaires de compute_metrics() qu'on garde dans le CSV, confusion_matrix
# (une liste de listes) n'y va pas, elle reste dans le metrics_{eval_on}.json complet
# sauvegardé à côté du checkpoint (voir main()), un CSV avec une colonne "liste
# imbriquée" serait pénible à relire pour les figures du rapport
COMPARISON_TABLE_COLUMNS = [
    "model",
    "channels",
    "train_on",
    "eval_on",
    "macro_f1",
    "rem_precision",
    "rem_recall",
    "rem_f1",
    "kappa",
    "accuracy",
]


def load_model_config(name: str) -> dict:
    """Lit `configs/model/{name}.yaml` (clés attendues : "family", "registry_name",
    "params", voir configs/model/attnsleep.yaml pour un exemple complet)"""
    path = CONFIGS_DIR / "model" / f"{name}.yaml"
    if not path.exists():
        raise FileNotFoundError(f"{path} introuvable - modèles disponibles dans {CONFIGS_DIR / 'model'}")
    with open(path, encoding="utf-8") as f:
        return yaml.safe_load(f)


def make_effective_checkpoint_config(
    model_name: str,
    channels: str,
    train_on: str,
    config: dict,
    epochs_override: int | None = None,
) -> dict:
    """Build the effective training configuration for checkpoint validation.

    Include command-line overrides without modifying the original YAML config.
    """
    effective_config = deepcopy(config)

    if effective_config["family"] == "torch" and epochs_override is not None:
        effective_config["params"]["n_epochs"] = epochs_override

    checkpoint_config = {
        "model": model_name,
        "channels": channels,
        "train_on": train_on,
        **effective_config,
    }

    if effective_config["family"] == "torch":
        checkpoint_config["checkpoint_selection"] = "best_val_macro_f1"

    return checkpoint_config


def validate_checkpoint_config(
    config_path: Path,
    expected_config: dict,
) -> None:
    """Reject missing or incompatible checkpoint metadata.

    Existing checkpoints must match the effective training configuration.
    Use --force to explicitly authorize retraining.
    """
    if not config_path.is_file():
        raise RuntimeError(
            f"Checkpoint configuration missing: {config_path}. "
            "Use --force to retrain."
        )

    try:
        with open(config_path, encoding="utf-8") as f:
            saved_config = json.load(f)
    except (OSError, json.JSONDecodeError) as exc:
        raise RuntimeError(
            f"Cannot read checkpoint configuration: {config_path}. "
            "Use --force to retrain."
        ) from exc

    if saved_config != expected_config:
        raise RuntimeError(
            f"Checkpoint configuration mismatch: {config_path}. "
            "The saved training configuration differs from the requested one. "
            "Use --force to retrain."
        )


def validate_checkpoint_selection_metadata(
    selection_path: Path,
    n_epochs: int,
) -> None:
    """Validate metadata describing the selected PyTorch checkpoint."""

    if not selection_path.is_file():
        raise RuntimeError(
            f"Checkpoint selection metadata missing: {selection_path}. "
            "Use --force to retrain."
        )

    try:
        with open(selection_path, encoding="utf-8") as f:
            metadata = json.load(f)
    except (OSError, json.JSONDecodeError) as exc:
        raise RuntimeError(
            f"Cannot read checkpoint selection metadata: {selection_path}. "
            "Use --force to retrain."
        ) from exc

    if not isinstance(metadata, dict):
        raise RuntimeError(
            f"Invalid checkpoint selection metadata: {selection_path}. "
            "Use --force to retrain."
        )

    best_epoch = metadata.get("best_epoch")
    best_score = metadata.get("best_val_macro_f1")

    valid = (
        metadata.get("selection_split") == "val"
        and metadata.get("selection_metric") == "macro_f1"
        and type(best_epoch) is int
        and 1 <= best_epoch <= n_epochs
        and type(best_score) in (int, float)
        and 0.0 <= best_score <= 1.0
    )

    if not valid:
        raise RuntimeError(
            f"Invalid checkpoint selection metadata: {selection_path}. "
            "Use --force to retrain."
        )


def channel_names_for(channel_config: str) -> list[str]:
    """Convertit une clé de `CHANNEL_CONFIGS` (exemple: "eeg_only") en la liste de noms de
    canaux correspondante (ex. ["EEG Fpz-Cz", "EEG Pz-Oz"]), c'est l'interface
    attendue par `features/classical_features.py::build_feature_matrix()`, déjà
    figée dans l'exemple du docstring de `composition.py::get_split_arrays()`"""
    return [CHANNEL_NAMES[i] for i in CHANNEL_CONFIGS[channel_config]]


def checkpoint_dir_for(model: str, channels: str, train_on: str, runs_dir: Path = RUNS_DIR) -> Path:
    """Dossier DÉTERMINISTE (pas un timestamp) par combinaison (modèle, canaux,
    train-on), permet de retrouver et sauter un entraînement déjà fait pour cette
    exacte combinaison au prochain appel, même principe "reprenable" que
    `scripts/preprocess.py::cache_all_records()`.
    Un `--force` écrase l'ancien checkpoint plutôt que d'en garder plusieurs."""
    return runs_dir / f"{model}__{channels}__{train_on}"


def train_or_load_model(
    model_name: str,
    channels: str,
    train_on: str,
    device: str,
    force: bool = False,
    epochs_override: int | None = None,
    runs_dir: Path = RUNS_DIR,
    cache_dir: Path = DEFAULT_CACHE_DIR,
    channel_stats_path: Path = DEFAULT_CHANNEL_STATS_PATH,
    recordings_df: pd.DataFrame | None = None,
    seed: int | None = None,
):
    """Construit et entraîne le modèle `model_name`, ou charge son checkpoint déjà
    existant pour (model_name, channels, train_on) si `force=False`.

    `seed`: Ajouté pour la répétition multi-seed (voir
    scripts/14_multi_seed_grid.py), défaut `None` -> comportement inchangé
    (aucun contrôle explicite du hasard, comme tous les runs officiels avant
    cet ajout)
    Quand fourni: `torch.manual_seed`/`torch.cuda.manual_seed_all`
    AVANT la construction du modèle/des DataLoaders (controle l'init des poids
    ET l'ordre de shuffle du DataLoader d'entraînement) pour la famille
    "torch", ou passé comme `random_state` à la factory pour la famille
    "classical" (voir models/classical.py, models/xgboost_model.py),
    AUCUN effet pour `classical_lr` (solveur 'lbfgs' déterministe), un effet
    réel pour `classical_rf`/`xgboost` (bootstrap/sous-échantillonnage)

    `epochs_override`: surcharge `n_epochs` (utile pour des runs courts de test,
    voir --epochs dans main()), ignoré pour la famille "classical" (pas de notion
    d'époque, car `.fit()` tourne une seule fois)

    `cache_dir`/`channel_stats_path`/`recordings_df`:
    Relayés tels quels à get_split_dataset()/get_split_arrays() (voir le fiochier composition.py),
    défauts inchangés (`recordings_df=None` -> composition.py charge
    recordings.parquet lui-meme) -> aucun impact sur les appels déjà existants

    Cela nous permet de pointer vers une cache alternative (par exemple pour des scripts comme
    scripts/08_wake_trim_sensitivity.py, qui compare des variantes du trim de Wake sans toucher a la cache officiel dans data/processed/),
    ou de passer une copie EN MÉMOIRE de recordings.parquet avec des colonnes
    "split" modifiées (par exemple scripts/09_sc_plus_st_experiment.py, qui teste
    l'entraînement combiné SC+ST sans jamais modifier le vrai recordings.parquet
    partagé par notre équipe)

    Retourne (modèle_ou_estimateur, family, in_channels)
    """
    config = load_model_config(model_name)
    family = config["family"]
    registry_name = config["registry_name"]
    in_channels = len(CHANNEL_CONFIGS[channels])

    effective_config = make_effective_checkpoint_config(
        model_name=model_name,
        channels=channels,
        train_on=train_on,
        config=config,
        epochs_override=epochs_override,
    )

    ckpt_dir = checkpoint_dir_for(model_name, channels, train_on, runs_dir)
    weights_path = ckpt_dir / ("model.pt" if family == "torch" else "model.pkl")

    if weights_path.exists() and not force:
        validate_checkpoint_config(
            ckpt_dir / "config.json",
            effective_config,
        )
        if family == "torch":
            validate_checkpoint_selection_metadata(
                ckpt_dir / "selection.json",
                n_epochs=effective_config["params"]["n_epochs"],
            )
        print(f"Checkpoint existant trouvé ({weights_path}) - entraînement sauté (--force pour réentraîner).")
        if family == "torch":
            model = REGISTRY[registry_name](in_channels)
            model.load_state_dict(torch.load(weights_path, map_location=device))
            model = model.to(device)
            return model, family, in_channels
        with open(weights_path, "rb") as f:
            return pickle.load(f), family, in_channels

    print(f"Pas de checkpoint pour {model_name}/{channels}/{train_on} - entraînement...")
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    if family == "torch":
        if seed is not None:
            torch.manual_seed(seed)
            torch.cuda.manual_seed_all(seed)
        model = REGISTRY[registry_name](in_channels).to(device)
        train_dataset = get_split_dataset(train_on, "train", channels, cache_dir=cache_dir, channel_stats_path=channel_stats_path, recordings_df=recordings_df)
        val_dataset = get_split_dataset(train_on, "val", channels, cache_dir=cache_dir, channel_stats_path=channel_stats_path, recordings_df=recordings_df)

        params = config["params"]
        n_epochs = epochs_override if epochs_override is not None else params["n_epochs"]

        # Poids de classe calculés UNIQUEMENT sur train (voir models/attnsleep/losses.py
        # et src/sleep_rem/data/normalization.py pour la même logique appliquée ailleurs
        # dans le projet, jamais laisser val/test influencer, même indirectement,
        # l'entraînement)
        class_weights = compute_class_weights(train_dataset.labels, num_classes=2)
        loss_fn = WeightedCrossEntropy(class_weights).to(device)

        optimizer = torch.optim.Adam(
            model.parameters(), lr=params["lr"], weight_decay=params.get("weight_decay", 0.0)
        )
        # MultiStepLR (pas StepLR): Une seule baisse de lr à l'époque indiquée, qui
        # reste ensuite constante, voir scripts/02_train_attnsleep_poc.py pour la
        # même justification.
        # Clé optionnelle: Tous les modèles torch n'ont pas de palier de lr (exemple: cnn1d.yaml n'en a pas)
        scheduler = None
        if "lr_decay_after_epoch" in params:
            decay_ratio = params["lr_after_decay"] / params["lr"]
            scheduler = torch.optim.lr_scheduler.MultiStepLR(
                optimizer, milestones=[params["lr_decay_after_epoch"]], gamma=decay_ratio
            )

        train_loader = DataLoader(train_dataset, batch_size=params["batch_size"], shuffle=True)
        val_loader = DataLoader(val_dataset, batch_size=params["batch_size"], shuffle=False)

        selection_info = train_torch_select_best(
            model=model,
            train_loader=train_loader,
            val_loader=val_loader,
            loss_fn=loss_fn,
            optimizer=optimizer,
            scheduler=scheduler,
            n_epochs=n_epochs,
            device=device,
        )

        # The model now contains the weights from the best validation epoch.
        torch.save(model.state_dict(), weights_path)

        selection_metadata = {
            "selection_split": "val",
            "selection_metric": "macro_f1",
            **selection_info,
        }

        with open(ckpt_dir / "selection.json", "w", encoding="utf-8") as f:
            json.dump(selection_metadata, f, indent=2)

    elif family == "classical":
        # Imports locaux (pas en haut du fichier): Ces 2 modules sont encore des
        # stubs TODO (Piste A, Rudy) au moment d'écrire ceci, un import en haut de
        # fichier ferait planter TOUT run_experiment.py (même pour attnsleep/cnn1d)
        # dès son chargement, pas seulement la branche "classical"
        from sleep_rem.features.classical_features import build_feature_matrix
        from sleep_rem.training.train_classical import fit_classical

        model = REGISTRY[registry_name](in_channels, random_state=seed)
        train_arrays = get_split_arrays(train_on, "train", channels, cache_dir=cache_dir, channel_stats_path=channel_stats_path, recordings_df=recordings_df)
        X_train = build_feature_matrix(train_arrays["signals"])
        model = fit_classical(model, X_train, train_arrays["labels"])

        with open(weights_path, "wb") as f:
            pickle.dump(model, f)

    else:
        raise ValueError(
            f"family inconnue dans configs/model/{model_name}.yaml : '{family}' (attendu : 'torch' ou 'classical')"
        )

    with open(ckpt_dir / "config.json", "w", encoding="utf-8") as f:
        json.dump(effective_config, f, indent=2)

    return model, family, in_channels


def predict_torch_on_loader(model, loader, device: str):
    """Return true labels and predicted classes from a PyTorch DataLoader.

    The caller decides which dataset split the loader represents.
    """
    model.eval()

    all_preds = []
    all_labels = []

    with torch.no_grad():
        for signals, labels in loader:
            logits = model(signals.to(device))

            all_preds.append(logits.argmax(dim=1).cpu())
            all_labels.append(labels.cpu())

    if not all_labels:
        raise ValueError("Prediction DataLoader is empty.")

    y_true = torch.cat(all_labels).numpy()
    y_pred = torch.cat(all_preds).numpy()

    return y_true, y_pred


def train_torch_select_best(
    model,
    train_loader,
    val_loader,
    loss_fn,
    optimizer,
    scheduler,
    n_epochs: int,
    device: str,
) -> dict:
    """Train one epoch at a time and restore the best validation model.

    Selection uses macro-F1 on the validation loader only.
    """
    if n_epochs < 1:
        raise ValueError("n_epochs must be at least 1.")

    best_val_macro_f1 = float("-inf")
    best_epoch = None
    best_state = None

    for epoch in range(1, n_epochs + 1):
        print(f"\n=== Training epoch {epoch}/{n_epochs} ===")

        train_torch_model(
            model=model,
            train_loader=train_loader,
            val_loader=val_loader,
            loss_fn=loss_fn,
            optimizer=optimizer,
            scheduler=scheduler,
            n_epochs=1,
            device=device,
        )

        y_true, y_pred = predict_torch_on_loader(
            model,
            val_loader,
            device,
        )

        metrics = compute_metrics(y_true, y_pred)
        val_macro_f1 = metrics["macro_f1"]

        print(f"Validation macro-F1: {val_macro_f1:.4f}")

        if val_macro_f1 > best_val_macro_f1:
            best_val_macro_f1 = val_macro_f1
            best_epoch = epoch

            # Make an independent CPU copy, including model buffers.
            best_state = {
                name: tensor.detach().cpu().clone()
                for name, tensor in model.state_dict().items()
            }

            print(f"New best model at epoch {epoch}!")

    # Restore the selected model rather than keeping the final epoch.
    model.load_state_dict(best_state)

    print(
        f"\nBest epoch: {best_epoch}/{n_epochs} | "
        f"Best validation macro-F1: {best_val_macro_f1:.4f}"
    )

    return {
        "best_epoch": best_epoch,
        "best_val_macro_f1": best_val_macro_f1,
    }


def evaluate(
    estimator,
    family: str,
    channels: str,
    eval_on: str,
    device: str,
    cache_dir: Path = DEFAULT_CACHE_DIR,
    channel_stats_path: Path = DEFAULT_CHANNEL_STATS_PATH,
    recordings_df: pd.DataFrame | None = None,
) -> dict:
    """Évalue `estimator` (modèle torch déjà entraîné, ou estimateur scikit-learn
    déjà `.fit()`) sur le split "test" de la composition `eval_on`, retourne le dict
    complet de `evaluation/metrics.py::compute_metrics()`

    `cache_dir`/`channel_stats_path`/`recordings_df`: voir train_or_load_model(), meme utilisation"""
    if family == "torch":
        dataset = get_split_dataset(eval_on, "test", channels, cache_dir=cache_dir, channel_stats_path=channel_stats_path, recordings_df=recordings_df)
        loader = DataLoader(dataset, batch_size=128, shuffle=False)

        y_true, y_pred = predict_torch_on_loader(
            estimator,
            loader,
            device,
        )

    elif family == "classical":
        from sleep_rem.features.classical_features import build_feature_matrix

        arrays = get_split_arrays(eval_on, "test", channels, cache_dir=cache_dir, channel_stats_path=channel_stats_path, recordings_df=recordings_df)
        X_eval = build_feature_matrix(arrays["signals"])
        y_true = arrays["labels"]
        y_pred = estimator.predict(X_eval)

    else:
        raise ValueError(f"family inconnue : '{family}'")

    return compute_metrics(y_true, y_pred)


COMPARISON_TABLE_KEY_COLUMNS = ["model", "channels", "train_on", "eval_on"]


def append_to_comparison_table(row: dict, comparison_table_path: Path = COMPARISON_TABLE_PATH) -> None:
    """Ajoute `row` à `results/comparison_table.csv`, une ligne par (model, channels,
    train_on, eval_on).
    Si une ligne existe déjà pour cette EXACTE combinaison (rerun du même `run_experiment.py`),
    elle est REMPLACÉE plutôt que dupliquée, sinon le tableau accumulerait des lignes
    obsolètes à chaque relance.

    Le tableau est systématiquement RETRIÉ (par model/channels/train_on/eval_on) avant
    d'être réécrit sur disque, ce fichier est maintenant suivi par git et partagé par
    toute l'équipe (chacun lance ses propres entraînements en local), un ordre fixe et
    déterministe évite des diffs Git bruyants/des conflits qui n'en sont pas vraiment
    (2 personnes qui ajoutent des lignes DIFFÉRENTES n'ont aucune raison de se marcher
    sur les pieds juste parce que pandas les aurait placées dans un ordre différent)"""
    comparison_table_path.parent.mkdir(parents=True, exist_ok=True)

    new_row = pd.DataFrame([row])

    if comparison_table_path.exists():
        table = pd.read_csv(comparison_table_path)
        same_combo = (table[COMPARISON_TABLE_KEY_COLUMNS] == pd.Series({k: row[k] for k in COMPARISON_TABLE_KEY_COLUMNS})).all(
            axis=1
        )
        table = pd.concat([table[~same_combo], new_row], ignore_index=True)
    else:
        table = new_row

    table = table.sort_values(by=COMPARISON_TABLE_KEY_COLUMNS, ignore_index=True)
    table.to_csv(comparison_table_path, index=False)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, help="Nom de configs/model/*.yaml (sans extension)")
    parser.add_argument("--channels", required=True, choices=list(CHANNEL_CONFIGS))
    parser.add_argument(
        "--train-on", required=True, dest="train_on", help="Nom de configs/data/*.yaml (sans extension)"
    )
    parser.add_argument(
        "--eval-on",
        required=True,
        dest="eval_on",
        help="Nom(s) de configs/data/*.yaml séparés par des virgules (ex. sc,st_placebo,st_temazepam)",
    )
    parser.add_argument("--device", default=None, choices=["cpu", "cuda"])
    parser.add_argument(
        "--force", action="store_true", help="Réentraîne même si un checkpoint existe déjà pour cette combinaison"
    )
    parser.add_argument(
        "--epochs",
        type=int,
        default=None,
        help="Surcharge n_epochs (pour tester vite) - ignoré pour les modèles classiques",
    )
    args = parser.parse_args()

    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    eval_on_list = [name.strip() for name in args.eval_on.split(",")]

    print(f"Device : {device}")
    estimator, family, _ = train_or_load_model(
        args.model, args.channels, args.train_on, device, force=args.force, epochs_override=args.epochs
    )

    ckpt_dir = checkpoint_dir_for(args.model, args.channels, args.train_on)

    for eval_on in eval_on_list:
        print(f"\nÉvaluation sur {eval_on}...")
        metrics = evaluate(estimator, family, args.channels, eval_on, device)

        with open(ckpt_dir / f"metrics_{eval_on}.json", "w", encoding="utf-8") as f:
            json.dump(metrics, f, indent=2)

        row = {
            "model": args.model,
            "channels": args.channels,
            "train_on": args.train_on,
            "eval_on": eval_on,
            **{k: metrics[k] for k in COMPARISON_TABLE_COLUMNS if k in metrics},
        }
        append_to_comparison_table(row)

        print(f"  macro_f1={metrics['macro_f1']:.3f}  rem_recall={metrics['rem_recall']:.3f}  kappa={metrics['kappa']:.3f}")

    print(f"\nRésultats ajoutés à {COMPARISON_TABLE_PATH}")


if __name__ == "__main__":
    main()
