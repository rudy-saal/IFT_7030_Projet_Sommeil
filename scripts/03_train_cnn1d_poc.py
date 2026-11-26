"""CNN1D diagnostic training on Sleep-EDF SC recordings.

By default, trains on one SC training recording and validates on one
SC validation recording. Use --full to load all SC train/val recordings.

Uses the shared PyTorch training loop and selects the best model
based on SC-val macro-F1.

The best model is kept in memory by default. Use --save-best to save
a diagnostic checkpoint under results/dev_runs/.

No official experiment results are written.

Examples:
    python scripts/03_train_cnn1d_poc.py --epochs 2
    python scripts/03_train_cnn1d_poc.py --full --epochs 10
"""

from pathlib import Path

import torch
import yaml
from torch.utils.data import DataLoader

from sleep_rem.config import CHANNEL_CONFIGS
from sleep_rem.data.composition import (
    get_split_dataset,
    load_recordings_index,
)
from sleep_rem.evaluation.metrics import (
    compute_metrics,
    majority_class_floor,
)
from sleep_rem.models.attnsleep.losses import (
    WeightedCrossEntropy,
    compute_class_weights,
)
from sleep_rem.models.registry import REGISTRY
from sleep_rem.training.train import train_torch_model

import argparse
from time import perf_counter
from datetime import datetime


CHANNELS = "eeg_eog"
BATCH_SIZE = 32
N_EPOCHS = 2


def select_sc_recordings(recordings_df, split, full=False):
    """Select one or all SC recordings from the requested split."""
    selected = recordings_df[
        (recordings_df["dataset"] == "SC")
        & (recordings_df["split"] == split)
    ]

    if not full:
        selected = selected.head(1)

    if selected.empty:
        raise ValueError(f"No SC recording found for split '{split}'.")

    return selected


@torch.no_grad()
def predict_all(model, loader, device):
    """Return true labels and predictions for a DataLoader."""
    model.eval()

    all_predictions = []
    all_labels = []

    for signals, labels in loader:
        signals = signals.to(device)

        logits = model(signals)
        predictions = logits.argmax(dim=1)

        all_predictions.append(predictions.cpu())
        all_labels.append(labels.cpu())

    y_pred = torch.cat(all_predictions).numpy()
    y_true = torch.cat(all_labels).numpy()

    return y_true, y_pred


def main():
    parser = argparse.ArgumentParser(description=__doc__)

    parser.add_argument(
        "--full",
        action="store_true",
        help="Use all SC training and validation recordings.",
    )

    parser.add_argument(
        "--epochs",
        type=int,
        default=N_EPOCHS,
        help="Number of training epochs (default: 2).",
    )

    parser.add_argument(
        "--save-best",
        action="store_true",
        help="Save the best validation checkpoint under results/dev_runs/.",
    )

    args = parser.parse_args()

    if args.epochs < 1:
        parser.error("--epochs must be at least 1")

    torch.manual_seed(42)

    device = "cuda" if torch.cuda.is_available() else "cpu"

    print(f"Device: {device}")

    # Load the CNN1D configuration.
    repo_root = Path(__file__).resolve().parents[1]
    config_path = repo_root / "configs" / "model" / "cnn1d.yaml"

    with open(config_path, encoding="utf-8") as file:
        config = yaml.safe_load(file)

    # Select one recording from each existing SC split.
    recordings_df = load_recordings_index()

    train_records = select_sc_recordings(
        recordings_df, "train", full=args.full
    )

    val_records = select_sc_recordings(
        recordings_df, "val", full=args.full
    )

    if args.full:
        print(f"Training recordings: {len(train_records)}")
        print(f"Validation recordings: {len(val_records)}")
    else:
        print(f"Training recording: {train_records.iloc[0]['record_id']}")
        print(f"Validation recording: {val_records.iloc[0]['record_id']}")

    # Load only the selected recordings into memory.
    train_dataset = get_split_dataset(
        "sc",
        "train",
        CHANNELS,
        recordings_df=train_records,
    )

    val_dataset = get_split_dataset(
        "sc",
        "val",
        CHANNELS,
        recordings_df=val_records,
    )

    print(f"Training epochs: {len(train_dataset)}")
    print(f"Validation epochs: {len(val_dataset)}")

    train_counts = torch.bincount(
        train_dataset.labels, minlength=2
    )

    val_counts = torch.bincount(
        val_dataset.labels, minlength=2
    )

    print(f"Training class counts: {train_counts.tolist()}")
    print(f"Validation class counts: {val_counts.tolist()}")

    # Build DataLoaders with a conservative batch size.
    train_loader = DataLoader(
        train_dataset,
        batch_size=BATCH_SIZE,
        shuffle=True,
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
    )

    # Construct the model through the shared registry.
    in_channels = len(CHANNEL_CONFIGS[CHANNELS])
    model = REGISTRY[config["registry_name"]](in_channels)

    n_parameters = sum(
        parameter.numel() for parameter in model.parameters()
    )

    print(f"CNN1D parameters: {n_parameters:,}")

    # Compute class weights using training labels only.
    class_weights = compute_class_weights(
        train_dataset.labels,
        num_classes=2,
    )

    print(f"Class weights: {class_weights.tolist()}")

    loss_fn = WeightedCrossEntropy(class_weights).to(device)

    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=config["params"]["lr"],
    )

    # Train one epoch at a time and select the best model using SC-val macro-F1.
    best_macro_f1 = float("-inf")
    best_epoch = None
    best_state = None

    start_time = perf_counter()

    for epoch in range(1, args.epochs + 1):
        print(f"\n=== CNN1D epoch {epoch}/{args.epochs} ===")

        # Keep the same model and optimizer across successive epochs.
        train_torch_model(
            model=model,
            train_loader=train_loader,
            val_loader=val_loader,
            loss_fn=loss_fn,
            optimizer=optimizer,
            scheduler=None,
            n_epochs=1,
            device=device,
        )

        # Evaluate the current model on SC-val.
        y_true, y_pred = predict_all(model, val_loader, device)
        current_metrics = compute_metrics(y_true, y_pred)

        current_macro_f1 = float(current_metrics["macro_f1"])

        print(
            f"Validation macro-F1: {current_macro_f1:.3f} | "
            f"REM precision: {current_metrics['rem_precision']:.3f} | "
            f"REM recall: {current_metrics['rem_recall']:.3f}"
        )

        # Preserve the parameters of the best-performing epoch.
        if current_macro_f1 > best_macro_f1:
            best_macro_f1 = current_macro_f1
            best_epoch = epoch

            best_state = {
                name: tensor.detach().cpu().clone()
                for name, tensor in model.state_dict().items()
            }

            print(f"New best model at epoch {epoch}!")

    # Restore the best model before the final evaluation.
    if best_state is None:
        raise RuntimeError("No model checkpoint was selected.")

    model.load_state_dict(best_state)

    elapsed_time = perf_counter() - start_time

    print(
        f"\nBest epoch: {best_epoch}/{args.epochs} | "
        f"Best validation macro-F1: {best_macro_f1:.3f}"
    )

    print(f"Training and validation time: {elapsed_time:.1f} seconds")


    # Report CUDA device and peak PyTorch GPU memory usage.
    if device == "cuda":
        print(f"Model device: {next(model.parameters()).device}")

        peak_gpu_memory = torch.cuda.max_memory_allocated() / (1024**2)

        print(f"Peak PyTorch GPU memory: {peak_gpu_memory:.1f} MiB")

    # Evaluate on the selected validation recording.
    print("\nEvaluating on the validation recording...")

    y_true, y_pred = predict_all(
        model,
        val_loader,
        device,
    )

    metrics = compute_metrics(y_true, y_pred)
    floor = majority_class_floor(y_true)

    # Optionally save the best model and its experiment metadata.
    if args.save_best:
        checkpoint_dir = repo_root / "results" / "dev_runs"
        checkpoint_dir.mkdir(parents=True, exist_ok=True)

        # Use a timestamp to preserve previous diagnostic checkpoints.
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
        scope = "full" if args.full else "single"

        checkpoint_path = checkpoint_dir / (
            f"cnn1d_{CHANNELS}_{scope}_e{args.epochs}_{timestamp}.pt"
        )

        if checkpoint_path.exists():
            raise FileExistsError(
                f"Checkpoint already exists: {checkpoint_path}"
            )

        # Store CPU weights and simple metadata in one checkpoint file.
        checkpoint = {
            "model_state_dict": best_state,
            "registry_name": config["registry_name"],
            "channels": CHANNELS,
            "dataset": "sc",
            "scope": scope,
            "seed": 42,
            "batch_size": BATCH_SIZE,
            "learning_rate": float(config["params"]["lr"]),
            "epochs_requested": int(args.epochs),
            "best_epoch": int(best_epoch),
            "best_val_macro_f1": float(best_macro_f1),
            "validation_metrics": {
                key: float(metrics[key])
                for key in (
                    "macro_f1",
                    "rem_precision",
                    "rem_recall",
                    "kappa",
                    "accuracy",
                )
            },
            "train_record_ids": train_records["record_id"].tolist(),
            "val_record_ids": val_records["record_id"].tolist(),
        }

        torch.save(checkpoint, checkpoint_path)

        print(f"\nDiagnostic checkpoint saved: {checkpoint_path}")

    print("\n=== CNN1D validation metrics ===")

    for key in (
        "macro_f1",
        "rem_precision",
        "rem_recall",
        "kappa",
        "accuracy",
    ):
        print(f"{key}: {metrics[key]:.3f}")

    print("\n=== Majority-class baseline ===")
    print(f"macro_f1: {floor['macro_f1']:.3f}")

    print("\nDiagnostic run completed.")

    if args.save_best:
        print("Diagnostic checkpoint saved. No official results were saved.")
    else:
        print("No checkpoints or official results were saved.")


if __name__ == "__main__":
    main()