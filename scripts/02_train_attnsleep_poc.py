"""Intégration réelle d'AttnSleep sur les vraies données SC (Jalon 3, Piste C).

Charge SC-train/SC-val (déjà normalisés, voir composition.py), construit AttnSleep
via le registre (models/registry.py), calcule les poids de classe (REM minoritaire,
voir models/attnsleep/losses.py), entraîne via training/train.py::train_torch_model
(sur GPU si disponible), puis évalue sur SC-val avec evaluation/metrics.py et compare
au plancher "classe majoritaire" (majority_class_floor)

Usage (depuis la racine du repo, avec le venv actif) :
    python scripts/02_train_attnsleep_poc.py --smoke       # run court (qq centaines
                                                            # d'époques, 3 époques),
                                                            # pour confirmer que tout
                                                            # tourne sur GPU sans
                                                            # erreur AVANT le vrai
                                                            # entraînement
    python scripts/02_train_attnsleep_poc.py               # vrai entraînement
                                                            # (hyperparamètres de
                                                            # configs/model/attnsleep.yaml),
                                                            # canaux eeg_eog par défaut
    python scripts/02_train_attnsleep_poc.py --channels eeg_only

Volontairement un script autonome plutôt qu'intégré à scripts/run_experiment.py
(encore un stub, c'est le travail du Jalon 4), celui-ci sert à valider que
l'intégration AttnSleep <-> composition.py <-> train_torch_model fonctionne de bout
en bout, pas encore à produire une ligne de results/comparison_table.csv
"""

import argparse
import sys
from pathlib import Path

import torch
import yaml
from torch.utils.data import DataLoader, Subset

from sleep_rem.config import CHANNEL_CONFIGS
from sleep_rem.data.composition import get_split_dataset
from sleep_rem.evaluation.metrics import compute_metrics, majority_class_floor
from sleep_rem.models.attnsleep.losses import WeightedCrossEntropy, compute_class_weights
from sleep_rem.models.registry import REGISTRY
from sleep_rem.training.train import train_torch_model

# Force stdout en UTF-8 sur Windows, voir scripts/preprocess.py pour la même correction
sys.stdout.reconfigure(encoding="utf-8")

REPO_ROOT = Path(__file__).resolve().parents[1]


def load_model_config(name: str) -> dict:
    """Lit configs/model/{name}.yaml, mêmes hyperparamètres de référence que ceux
    documentés dans doc/ARCHITECTURE.md section 5 (lr, batch_size, n_epochs, etc.)"""
    path = REPO_ROOT / "configs" / "model" / f"{name}.yaml"
    with open(path, encoding="utf-8") as f:
        return yaml.safe_load(f)


def _labels_of(dataset) -> torch.Tensor:
    """Récupère le tenseur de labels d'un SleepEpochsDataset, même enveloppé dans
    un Subset (utilisé par --smoke ci-dessous), torch.utils.data.Subset n'expose
    pas directement .labels, seulement .dataset (l'original complet) + .indices
    (les indices retenus)."""
    if isinstance(dataset, Subset):
        return dataset.dataset.labels[dataset.indices]
    return dataset.labels


@torch.no_grad()
def predict_all(model: torch.nn.Module, loader: DataLoader, device: str) -> tuple:
    """Fait une passe complète (sans gradient) sur `loader`, retourne
    (y_pred, y_true) en numpy, prêt pour evaluation/metrics.py::compute_metrics()"""
    model.eval()
    all_preds, all_labels = [], []
    for signals, labels in loader:
        logits = model(signals.to(device))
        all_preds.append(logits.argmax(dim=1).cpu())
        all_labels.append(labels)
    return torch.cat(all_preds).numpy(), torch.cat(all_labels).numpy()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--channels", default="eeg_eog", choices=list(CHANNEL_CONFIGS))
    parser.add_argument(
        "--smoke",
        action="store_true",
        help="Run court (sous-ensemble des époques, 3 époques d'entraînement) pour "
        "valider le pipeline AVANT de lancer le vrai entraînement (~100 époques).",
    )
    parser.add_argument(
        "--epochs",
        type=int,
        default=None,
        help="Surcharge le nombre d'époques (ex. 2) pour chronométrer un run sur les "
        "VRAIES données complètes avant de lancer les 100 époques de référence, sans "
        "passer par le sous-échantillonnage de --smoke.",
    )
    args = parser.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Device : {device}" + (f" ({torch.cuda.get_device_name(0)})" if device == "cuda" else " (PAS de GPU détecté !)"))

    config = load_model_config("attnsleep")
    in_channels = len(CHANNEL_CONFIGS[args.channels])

    print(f"\nChargement de SC-train/SC-val (canaux={args.channels}, in_channels={in_channels})...")
    train_dataset = get_split_dataset("sc", "train", args.channels)
    val_dataset = get_split_dataset("sc", "val", args.channels)
    print(f"  train : {len(train_dataset)} époques, val : {len(val_dataset)} époques")

    n_epochs = config["params"]["n_epochs"]
    if args.smoke:
        # Sous-ensemble + peu d'époques, juste pour confirmer que tout tourne sur
        # GPU sans erreur avant de lancer le vrai entraînement (voir le plan, étape
        # C.6), get_split_dataset() a déjà chargé tout SC-train/val en RAM, Subset
        # ne fait que sélectionner des indices, ça n'évite pas ce chargement, mais
        # ça accélère la boucle d'entraînement elle-même (le vrai goulot ici)
        train_dataset = Subset(train_dataset, range(min(2000, len(train_dataset))))
        val_dataset = Subset(val_dataset, range(min(500, len(val_dataset))))
        n_epochs = 3
        print(f"  --smoke : sous-ensemble à {len(train_dataset)}/{len(val_dataset)} époques, {n_epochs} époques")

    if args.epochs is not None:
        n_epochs = args.epochs

    train_loader = DataLoader(train_dataset, batch_size=config["params"]["batch_size"], shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=config["params"]["batch_size"], shuffle=False)

    model = REGISTRY["attnsleep"](in_channels)
    print(f"\nModèle AttnSleep : {sum(p.numel() for p in model.parameters()):,} paramètres")

    # Poids de classe (REM minoritaire) calculés UNIQUEMENT sur train (jamais sur
    # val/test), même logique que les stats de normalisation (voir
    # src/sleep_rem/data/normalization.py), pour ne jamais laisser le jeu de
    # validation influencer, même indirectement, l'entraînement
    class_weights = compute_class_weights(_labels_of(train_dataset), num_classes=2)
    print(f"Poids de classe [non-REM, REM] : {[round(w, 3) for w in class_weights.tolist()]}")

    # .to(device) explicite: WeightedCrossEntropy enregistre class_weights comme
    # buffer (voir losses.py),
    # Mais train_torch_model() ne déplace que `model` sur
    # le device, pas `loss_fn`, sans cette ligne, class_weights resterait sur CPU
    # pendant que les logits seraient sur GPU (erreur de device mismatch).
    loss_fn = WeightedCrossEntropy(class_weights).to(device)

    optimizer = torch.optim.Adam(
        model.parameters(), lr=config["params"]["lr"], weight_decay=config["params"]["weight_decay"]
    )
    # MultiStepLR (pas StepLR): On veut UNE SEULE baisse de lr à l'époque 10 (lr
    # 1e-3 -> 1e-4, qui reste ensuite constant), pas une baisse répétée toutes les
    # 10 époques (ce que ferait StepLR avec step_size=10 sur un entraînement de 100
    # époques)
    decay_ratio = config["params"]["lr_after_decay"] / config["params"]["lr"]
    scheduler = torch.optim.lr_scheduler.MultiStepLR(
        optimizer, milestones=[config["params"]["lr_decay_after_epoch"]], gamma=decay_ratio
    )

    print(f"\nEntraînement ({n_epochs} époques, batch={config['params']['batch_size']})...")
    train_torch_model(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        loss_fn=loss_fn,
        optimizer=optimizer,
        scheduler=scheduler,
        n_epochs=n_epochs,
        device=device,
    )

    print("\nÉvaluation sur SC-val (métriques complètes, pas juste l'accuracy par époque)...")
    y_pred, y_true = predict_all(model, val_loader, device)
    metrics = compute_metrics(y_true, y_pred)
    floor = majority_class_floor(y_true)

    print("\n=== AttnSleep sur SC-val ===")
    for key, value in metrics.items():
        print(f"  {key}: {value}")
    print("\n=== Plancher (classe majoritaire) ===")
    for key, value in floor.items():
        print(f"  {key}: {value}")

    if args.smoke:
        print("\n(--smoke : run trop court/sur sous-ensemble pour une comparaison significative au plancher)")
    elif metrics["macro_f1"] > floor["macro_f1"]:
        print(f"\nAttnSleep bat le plancher macro-F1 ({metrics['macro_f1']:.3f} > {floor['macro_f1']:.3f}) ✓")
    else:
        print(f"\nATTENTION : AttnSleep NE bat PAS le plancher macro-F1 ({metrics['macro_f1']:.3f} <= {floor['macro_f1']:.3f})")


if __name__ == "__main__":
    main()
