"""
Entraîne et évalue TinySleepNet (voir src/sleep_rem/models/tinysleepnet.py pour
l'architecture et pourquoi ce modèle a besoin d'un script dédié plutôt que de passer
par scripts/run_experiment.py::train_or_load_model())

Reproduit fidèlement le schéma de batching séquentiel à état persistant de
l'implémentation originale (minibatching.py::iterate_batch_multiple_seq_minibatches,
voire github.com/akaraspt/tinysleepnet):
  - les nuits d'entraînement sont réparties en groupes de `batch_size` nuits
    traitées EN PARALLÈLE;
  - chaque groupe est parcouru par chunks consécutifs de `seq_length` époques,
    l'état caché du LSTM étant transmis d'un chunk au suivant (rétropropagation
    tronquée dans le temps), et remis à zéro seulement au début d'un nouveau
    groupe de nuits;
  - les nuits plus courtes que les autres du même groupe sont complétées par du
    remplissage à zéro, masqué dans la perte via `batch_weights`.

Utilisation (depuis la racine du projet, avec le venv actif):
    python scripts/12_train_tinysleepnet.py --channels eeg_eog
    python scripts/12_train_tinysleepnet.py --channels eeg_only,eog_only,eeg_eog
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

sys.stdout.reconfigure(encoding="utf-8")

sys.path.insert(0, str(Path(__file__).resolve().parent))
import run_experiment  # noqa: E402

from sleep_rem.config import CHANNEL_CONFIGS  # noqa: E402
from sleep_rem.data.composition import DEFAULT_CACHE_DIR, DEFAULT_CHANNEL_STATS_PATH, get_split_arrays  # noqa: E402
from sleep_rem.evaluation.metrics import compute_metrics  # noqa: E402
from sleep_rem.models.registry import REGISTRY  # noqa: E402

MODEL_NAME = "tinysleepnet"
TRAIN_ON = "sc"
EVAL_SETS = ["sc", "st_placebo", "st_temazepam"]


def load_config() -> dict:
    return run_experiment.load_model_config(MODEL_NAME)["params"]


def group_by_record(arrays: dict) -> list[tuple[np.ndarray, np.ndarray]]:
    """
    Regroupe les tableaux plats (signals/labels/record_id_per_epoch) en une
    liste de (signals, labels) PAR NUIT, dans l'ordre de première apparition
    (déjà chronologique au sein de chaque nuit, voir
    composition.py::load_epochs_for_records(), qui concatène nuit par nuit)
    """
    record_ids = arrays["record_id_per_epoch"]
    _, first_idx = np.unique(record_ids, return_index=True)
    ordered_ids = record_ids[np.sort(first_idx)]

    records = []
    for rid in ordered_ids:
        mask = record_ids == rid
        records.append((arrays["signals"][mask], arrays["labels"][mask]))
    return records


def iterate_batch_multiple_seq(
    records: list[tuple[np.ndarray, np.ndarray]],
    batch_size: int,
    seq_length: int,
    in_channels: int,
    shuffle: bool = False,
    rng: np.random.Generator | None = None,
):
    """
    Port direct de minibatching.py::iterate_batch_multiple_seq_minibatches
    (dépot officiel TinySleepNet), voir docstring du module pour la logique.

    `augment_seq` (saut aléatoire d'époques en début de nuit) du script original
    n'est PAS repris ici (augmentation de données, pas une partie de
    l'architecture/protocole d'entraînement central, jugée hors scope).
    """
    n = len(records)
    order = np.arange(n)
    if shuffle:
        rng.shuffle(order)

    n_loops = -(-n // batch_size)
    for loop_idx in range(n_loops):
        group_indices = order[loop_idx * batch_size:(loop_idx + 1) * batch_size]
        group = [records[i] for i in group_indices]

        max_len = max(len(signals) for signals, _ in group)
        n_chunks = -(-max_len // seq_length)

        for chunk_idx in range(n_chunks):
            start_loop = chunk_idx == 0
            start, end = chunk_idx * seq_length, (chunk_idx + 1) * seq_length

            batch_x = np.zeros((batch_size, seq_length, in_channels, 3000), dtype=np.float32)
            batch_y = np.zeros((batch_size, seq_length), dtype=np.int64)
            batch_w = np.zeros((batch_size, seq_length), dtype=np.float32)
            batch_len = np.zeros(batch_size, dtype=np.int64)

            for i in range(min(batch_size, len(group))):
                signals, labels = group[i]
                chunk_signals, chunk_labels = signals[start:end], labels[start:end]
                length = len(chunk_signals)
                batch_x[i, :length] = chunk_signals
                batch_y[i, :length] = chunk_labels
                batch_w[i, :length] = 1.0
                batch_len[i] = length

            yield batch_x, batch_y, batch_w, batch_len, start_loop


def run_epoch(
    model,
    records: list[tuple[np.ndarray, np.ndarray]],
    device: str,
    batch_size: int,
    seq_length: int,
    in_channels: int,
    class_weights: torch.Tensor,
    l2_weight_decay: float,
    clip_grad_norm: float,
    optimizer=None,
    rng: np.random.Generator | None = None,
) -> dict:
    """
    Une passe complète sur `records` (entraînement si `optimizer` est fourni,
    évaluation sinon).
    Retourne les métriques (compute_metrics) calculées
    uniquement sur les époques RÉELLES (jamais sur le remplissage masqué).
    """
    is_training = optimizer is not None
    model.train(is_training)

    all_preds, all_trues = [], []
    total_loss, total_weight = 0.0, 0.0
    state = None

    for batch_x, batch_y, batch_w, _, start_loop in iterate_batch_multiple_seq(
        records, batch_size, seq_length, in_channels, shuffle=is_training, rng=rng
    ):
        x = torch.from_numpy(batch_x).to(device)
        y = torch.from_numpy(batch_y).to(device)
        w = torch.from_numpy(batch_w).to(device)

        if start_loop:
            state = model.zero_state(batch_size, device)
        elif is_training:
            # Rétropropagation tronquée dans le temps: l'état est transmis,
            # mais le graphe de calcul du chunk précédent ne l'est pas
            state = tuple(s.detach() for s in state)

        with torch.set_grad_enabled(is_training):
            logits, state = model(x, state)
            flat_logits = logits.reshape(-1, logits.shape[-1])
            flat_y = y.reshape(-1)
            flat_w = w.reshape(-1)

            per_sample_loss = F.cross_entropy(flat_logits, flat_y, weight=class_weights, reduction="none")
            masked_loss = (per_sample_loss * flat_w).sum() / flat_w.sum()

            if is_training:
                # Pénalité L2, SEULEMENT sur les noyaux de convolution du CNN
                # (voir TinySleepNetCNN.l2_penalized_params et regularization_loss()
                # dans le dépôt original, le LSTM et la couche de sortie n'y sont PAS soumis)
                l2_loss = sum((p**2).sum() * 0.5 for p in model.cnn.l2_penalized_params) * l2_weight_decay
                loss = masked_loss + l2_loss

                optimizer.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), clip_grad_norm)
                optimizer.step()

        valid = batch_w.reshape(-1) > 0
        preds = flat_logits.argmax(dim=-1).detach().cpu().numpy()[valid]
        trues = batch_y.reshape(-1)[valid]
        all_preds.extend(preds.tolist())
        all_trues.extend(trues.tolist())
        total_loss += masked_loss.item() * flat_w.sum().item()
        total_weight += flat_w.sum().item()

    metrics = compute_metrics(np.array(all_trues), np.array(all_preds))
    metrics["loss"] = total_loss / total_weight
    return metrics


def train_tinysleepnet(
    channels: str,
    device: str,
    force: bool = False,
    train_on: str = TRAIN_ON,
    runs_dir: Path = run_experiment.RUNS_DIR,
    cache_dir: Path = DEFAULT_CACHE_DIR,
    channel_stats_path: Path = DEFAULT_CHANNEL_STATS_PATH,
    recordings_df=None,
    seed: int = 42,
):
    """
    `train_on`/`runs_dir`/`cache_dir`/`channel_stats_path`/`recordings_df`: mêmes
    surcharges que run_experiment.py::train_or_load_model(), défauts inchangés ->
    aucun impact sur les appels existants (ex. main() ci-dessous).
    Permet de réutiliser ce script pour l'entraînement combiné SC+ST
    (voir scripts/09_sc_plus_st_experiment.py) et l'analyse de sensibilité du
    trim de Wake (voir scripts/08_wake_trim_sensitivity.py) sans dupliquer toute
    la logique d'entraînement.

    `seed`: défaut 42 inchangé (meme valeur qu'avant, codée en dur).
    Controle maintenant À LA FOIS l'init des poids du modèle (`torch.manual_seed`, ignoré
    auparavant) ET l'ordre de shuffle des mini-batches (`rng` plus bas, déja
    seedé à 42 en dur avant, maintenant paramétrable), ajouté pour la
    répétition multi-seed (voir scripts/14_multi_seed_grid.py).
    """
    config = load_config()
    in_channels = len(CHANNEL_CONFIGS[channels])

    ckpt_dir = run_experiment.checkpoint_dir_for(MODEL_NAME, channels, train_on, runs_dir=runs_dir)
    weights_path = ckpt_dir / "model.pt"

    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    model = REGISTRY[MODEL_NAME](in_channels).to(device)

    if weights_path.exists() and not force:
        print(f"Checkpoint existant trouvé ({weights_path}) - entraînement sauté (--force pour réentraîner).")
        model.load_state_dict(torch.load(weights_path, map_location=device))
        return model

    print(f"Pas de checkpoint pour {MODEL_NAME}/{channels}/{train_on} - entraînement...")
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    train_arrays = get_split_arrays(train_on, "train", channels, recordings_df=recordings_df, cache_dir=cache_dir, channel_stats_path=channel_stats_path)
    val_arrays = get_split_arrays(train_on, "val", channels, recordings_df=recordings_df, cache_dir=cache_dir, channel_stats_path=channel_stats_path)
    train_records = group_by_record(train_arrays)
    val_records = group_by_record(val_arrays)

    labels_concat = torch.from_numpy(np.concatenate([lab for _, lab in train_records]))
    class_counts = torch.bincount(labels_concat, minlength=2).float()
    class_weights = (len(labels_concat) / (2 * class_counts)).to(device)
    print(f"Poids de classe (SC-train) : {class_weights.tolist()}")

    optimizer = torch.optim.Adam(model.parameters(), lr=config["lr"])
    rng = np.random.default_rng(seed=seed)

    best_val_macro_f1 = float("-inf")
    best_epoch = None
    best_state = None
    epochs_without_improvement = 0

    for epoch in range(1, config["n_epochs"] + 1):
        train_metrics = run_epoch(
            model, train_records, device, config["batch_size"], config["seq_length"], in_channels,
            class_weights, config["l2_weight_decay"], config["clip_grad_norm"], optimizer=optimizer, rng=rng,
        )
        val_metrics = run_epoch(
            model, val_records, device, config["batch_size"], config["seq_length"], in_channels,
            class_weights, config["l2_weight_decay"], config["clip_grad_norm"], optimizer=None,
        )
        print(
            f"[{epoch}/{config['n_epochs']}] train loss={train_metrics['loss']:.4f} macro_f1={train_metrics['macro_f1']:.4f} | "
            f"val loss={val_metrics['loss']:.4f} macro_f1={val_metrics['macro_f1']:.4f}"
        )

        if val_metrics["macro_f1"] > best_val_macro_f1:
            best_val_macro_f1 = val_metrics["macro_f1"]
            best_epoch = epoch
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            epochs_without_improvement = 0
            print(f"  Nouveau meilleur modèle (époque {epoch})")
        else:
            epochs_without_improvement += 1
            if epochs_without_improvement > config["patience"]:
                print(f"*** Arrêt anticipé (aucune amélioration depuis {config['patience']} époques) ***")
                break

    model.load_state_dict(best_state)
    torch.save(model.state_dict(), weights_path)

    with open(ckpt_dir / "config.json", "w", encoding="utf-8") as f:
        json.dump({"model": MODEL_NAME, "channels": channels, "train_on": train_on, **config}, f, indent=2)
    with open(ckpt_dir / "selection.json", "w", encoding="utf-8") as f:
        json.dump({"selection_split": "val", "selection_metric": "macro_f1", "best_epoch": best_epoch, "best_val_macro_f1": best_val_macro_f1}, f, indent=2)

    print(f"Meilleur modèle : époque {best_epoch}, macro-F1 validation = {best_val_macro_f1:.4f}")
    return model


def evaluate_tinysleepnet(
    model,
    channels: str,
    eval_on: str,
    device: str,
    cache_dir: Path = DEFAULT_CACHE_DIR,
    channel_stats_path: Path = DEFAULT_CHANNEL_STATS_PATH,
    recordings_df=None,
) -> dict:
    config = load_config()
    in_channels = len(CHANNEL_CONFIGS[channels])
    arrays = get_split_arrays(eval_on, "test", channels, recordings_df=recordings_df, cache_dir=cache_dir, channel_stats_path=channel_stats_path)
    records = group_by_record(arrays)
    metrics = run_epoch(
        model, records, device, config["batch_size"], config["seq_length"], in_channels,
        class_weights=None, l2_weight_decay=0.0, clip_grad_norm=0.0, optimizer=None,
    )
    return metrics


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--channels", default="eeg_only,eog_only,eeg_eog", help="Configs de canaux à entraîner/évaluer, séparées par des virgules")
    parser.add_argument("--force", action="store_true", help="Réentraîne même si un checkpoint existe déjà")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()

    for channels in args.channels.split(","):
        print(f"\n=== TinySleepNet / {channels} ===")
        model = train_tinysleepnet(channels, args.device, force=args.force)

        for eval_on in EVAL_SETS:
            metrics = evaluate_tinysleepnet(model, channels, eval_on, args.device)
            print(f"  eval_on={eval_on} : macro_f1={metrics['macro_f1']:.4f} kappa={metrics['kappa']:.4f}")
            row = {
                "model": MODEL_NAME, "channels": channels, "train_on": TRAIN_ON, "eval_on": eval_on,
                **{c: metrics[c] for c in run_experiment.COMPARISON_TABLE_COLUMNS if c not in ("model", "channels", "train_on", "eval_on")},
            }
            run_experiment.append_to_comparison_table(row)


if __name__ == "__main__":
    main()
