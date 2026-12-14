"""Entraîne et évalue Mamba (voir src/sleep_rem/models/mamba_sleep.py pour
l'architecture et pourquoi ce modèle a besoin d'un script dédié, pas
scripts/run_experiment.py)

**CE SCRIPT DOIT ÊTRE LANCÉ DEPUIS WSL2**, pas le venv Windows habituel,
`mamba_ssm` (noyaux CUDA personnalisés) ne supporte pas Windows nativement.
Non-bloquant pour Mathieu/Rudy si leur machine est déjà sous Linux/Mac

## Installation (une seule fois, dans WSL2, Ubuntu-22.04 ou plus récent, car besoin de glibc 2.32+):

    wsl --install -d Ubuntu-22.04   # si pas déjà fait
    wsl -d Ubuntu-22.04
    curl -LsSf https://astral.sh/uv/install.sh | sh && source $HOME/.local/bin/env
    uv python install 3.10
    uv venv --python 3.10 $HOME/venvs/sleep-rem-mamba
    source $HOME/venvs/sleep-rem-mamba/bin/activate
    uv pip install 'torch==2.10.*' --index-url https://download.pytorch.org/whl/cu126
    uv pip install 'https://github.com/Dao-AILab/causal-conv1d/releases/download/v1.7.0/causal_conv1d-1.7.0%2Bcu12torch2.10cxx11abiTRUE-cp310-cp310-linux_x86_64.whl'
    uv pip install 'https://github.com/state-spaces/mamba/releases/download/v2.3.2.post1/mamba_ssm-2.3.2.post1%2Bcu12torch2.10cxx11abiTRUE-cp310-cp310-linux_x86_64.whl'
    uv pip install numpy scipy pandas pyyaml scikit-learn pyarrow xgboost tqdm
    cd /mnt/c/Users/<user>/<chemin vers ce repo>
    uv pip install -e . --no-deps

(Les URLs de roues précompilées ci-dessus sont celles trouvées valides le
2026-12-12 pour torch 2.10/CUDA 12/Python 3.10/Linux x86_64, vérifier
https://github.com/Dao-AILab/causal-conv1d/releases et
https://github.com/state-spaces/mamba/releases si une version plus récente
est souhaitée, les noms de fichiers encodent torch/CUDA/Python/ABI exacts.)

## Usage (depuis WSL2, une fois l'environnement ci-dessus activé):
    python scripts/13_train_mamba_sleep.py --channels eeg_eog
    python scripts/13_train_mamba_sleep.py --channels eeg_only,eog_only,eeg_eog

Contrairement à TinySleepNet (séquences tronquées de 20 époques, état
transmis entre mini-batches), Mamba est linéaire en longueur de séquence, on
déroule une NUIT ENTIÈRE d'un coup (`MambaSleepNet.forward()` prend
directement `(n_époques_de_cette_nuit, in_channels, 3000)`), `batch_size=1`
nuit à la fois (pas de parallélisme inter-nuits dans cette version, testé et
largement suffisant: <1s/nuit, <0.5 Go de mémoire GPU pour la nuit la plus
longue de SC, voir le smoke test de validation du 2026-12-12)
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

sys.stdout.reconfigure(encoding="utf-8")

sys.path.insert(0, str(Path(__file__).resolve().parent))
import run_experiment  # noqa: E402

from sleep_rem.config import CHANNEL_CONFIGS  # noqa: E402
from sleep_rem.data.composition import DEFAULT_CACHE_DIR, DEFAULT_CHANNEL_STATS_PATH, get_split_arrays  # noqa: E402
from sleep_rem.evaluation.metrics import compute_metrics  # noqa: E402
from sleep_rem.models.mamba_sleep import make_mamba_sleep  # noqa: E402

MODEL_NAME = "mamba"
TRAIN_ON = "sc"
EVAL_SETS = ["sc", "st_placebo", "st_temazepam"]


def group_by_record(arrays: dict) -> list[tuple[np.ndarray, np.ndarray]]:
    """
    Regroupe les tableaux plats (signals/labels/record_id_per_epoch) en une
    liste de (signals, labels) PAR NUIT, dans l'ordre de première apparition
    (déjà chronologique au sein de chaque nuit, voir composition.py).
    Même logique que scripts/12_train_tinysleepnet.py::group_by_record(), dupliquée
    volontairement ici, scripts d'analyse indépendants (convention déjà établie
    pour 07-12)."""
    record_ids = arrays["record_id_per_epoch"]
    _, first_idx = np.unique(record_ids, return_index=True)
    ordered_ids = record_ids[np.sort(first_idx)]

    records = []
    for rid in ordered_ids:
        mask = record_ids == rid
        records.append((arrays["signals"][mask], arrays["labels"][mask]))
    return records


def run_one_night(
    model, signals_np: np.ndarray, labels_np: np.ndarray, device: str,
    class_weights: torch.Tensor | None, clip_grad_norm: float, optimizer=None,
) -> tuple[float, np.ndarray, np.ndarray]:
    """
    Une nuit = un pas d'entraînement complet (si `optimizer` fourni) ou une
    passe d'évaluation (sinon).
    Pas de découpage en chunks ni d'état à transmettre d'un appel à l'autre (contrairement à TinySleepNet),
    Mamba traite la nuit entière en un seul forward grâce à sa complexité linéaire
    """
    is_training = optimizer is not None
    model.train(is_training)

    x = torch.from_numpy(signals_np).float().to(device)
    y = torch.from_numpy(labels_np).long().to(device)

    with torch.set_grad_enabled(is_training):
        logits = model(x)
        loss = torch.nn.functional.cross_entropy(logits, y, weight=class_weights)

        if is_training:
            if not torch.isfinite(loss):
                # Instabilité numérique ponctuelle déjà observée avec Mamba (voir
                # docstring du module: une instabilité tardive, "époque 51+", avait
                # été vue sur l'entraînement SC seul). Ici, une nuit précise du jeu
                # SC+ST combiné produit un loss NaN dès l'époque 1.
                # `clip_grad_norm_` ne protège PAS contre un gradient DÉJÀ NaN (la
                # norme d'un tenseur NaN est NaN, donc rien n'est mis à l'échelle),
                # sans cette garde, le `.step()` suivant corromprait DÉFINITIVEMENT
                # tous les poids du modèle (confirmé empiriquement: toutes les
                # époques après la 1ère restaient bloquées à un macro-F1 dégénéré
                # constant).
                # On ignore donc cette nuit pour la mise à jour des poids
                # (pas de `.backward()`/`.step()`), sans compter sa perte dans la
                # moyenne de l'époque (voir run_epoch())
                optimizer.zero_grad()
                y_pred = logits.argmax(dim=-1).detach().cpu().numpy()
                return None, labels_np, y_pred
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), clip_grad_norm)
            optimizer.step()

    y_pred = logits.argmax(dim=-1).detach().cpu().numpy()
    return loss.item(), labels_np, y_pred


def run_epoch(
    model, records: list[tuple[np.ndarray, np.ndarray]], device: str,
    class_weights: torch.Tensor | None, clip_grad_norm: float, optimizer=None,
) -> dict:
    """
    Une "époque d'entraînement" (au sens ML, pas une époque de sommeil de
    30s) = une passe sur TOUTES les nuits de `records`, une nuit à la fois
    """
    total_loss, n_losses = 0.0, 0
    all_trues, all_preds = [], []

    for signals_np, labels_np in records:
        loss, y_true, y_pred = run_one_night(model, signals_np, labels_np, device, class_weights, clip_grad_norm, optimizer)
        # `loss is None`: Nuit numériquement instable ignorée pour la mise à
        # jour des poids (voir run_one_night()), on ne compte pas non plus sa
        # perte dans la moyenne, mais ses prédictions restent dans les métriques
        # (le modèle PRODUIT bien une sortie pour cette nuit, juste pas fiable
        # cette époque-là)
        if loss is not None:
            total_loss += loss
            n_losses += 1
        all_trues.append(y_true)
        all_preds.append(y_pred)

    metrics = compute_metrics(np.concatenate(all_trues), np.concatenate(all_preds))
    metrics["loss"] = total_loss / n_losses if n_losses > 0 else float("nan")
    return metrics


def train_mamba(
    channels: str,
    device: str,
    force: bool = False,
    train_on: str = TRAIN_ON,
    runs_dir: Path = run_experiment.RUNS_DIR,
    cache_dir: Path = DEFAULT_CACHE_DIR,
    channel_stats_path: Path = DEFAULT_CHANNEL_STATS_PATH,
    recordings_df=None,
    seed: int | None = None,
):
    """
    `train_on`/`runs_dir`/`cache_dir`/`channel_stats_path`/`recordings_df`: mêmes
    surcharges que run_experiment.py::train_or_load_model()/scripts/12_train_tinysleepnet.py::train_tinysleepnet(),
    défauts inchangés -> aucun impact sur main() ci-dessous.
    Permet de réutiliser ce script pour l'entraînement combiné SC+ST
    (voir scripts/09_sc_plus_st_experiment.py) et l'analyse de sensibilité du
    trim de Wake (voir scripts/08_wake_trim_sensitivity.py)

    `seed`: défaut `None` -> comportement inchangé (AUCUN contrôle du hasard,
    comme tous les runs officiels avant cet ajout, l'init des poids dépend de
    l'état global non-seedé de torch).
    Quand fourni, contrôle l'init des poids via `torch.manual_seed`, Mamba n'a pas de shuffle de nuits (voir
    run_epoch() plus haut), donc contrairement à TinySleepNet c'est la SEULE
    source de variance contrôlée ici, ajouté pour la répétition multi-seed
    (voir le script scripts/14_multi_seed_grid.py)
    """
    config = run_experiment.load_model_config(MODEL_NAME)["params"]
    in_channels = len(CHANNEL_CONFIGS[channels])

    ckpt_dir = run_experiment.checkpoint_dir_for(MODEL_NAME, channels, train_on, runs_dir=runs_dir)
    weights_path = ckpt_dir / "model.pt"
    selection_path = ckpt_dir / "selection.json"

    if seed is not None:
        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    model = make_mamba_sleep(in_channels).to(device)

    # `selection.json` n'est écrit qu'à la toute fin (early-stop ou n_epochs
    # atteint, voir plus bas), sa présence est donc le vrai signal "entraînement
    # terminé", pas juste l'existence de model.pt (qui, lui, est maintenant
    # sauvegardé à CHAQUE amélioration, voir plus bas, pour survivre à une
    # interruption externe du processus sans tout reperdre, déjà observé une
    # fois sur ce script, cause externe non identifiée
    fully_trained = weights_path.exists() and selection_path.exists()
    if fully_trained and not force:
        print(f"Checkpoint existant trouvé ({weights_path}) - entraînement sauté (--force pour réentraîner).")
        model.load_state_dict(torch.load(weights_path, map_location=device))
        return model

    ckpt_dir.mkdir(parents=True, exist_ok=True)

    train_arrays = get_split_arrays(train_on, "train", channels, recordings_df=recordings_df, cache_dir=cache_dir, channel_stats_path=channel_stats_path)
    val_arrays = get_split_arrays(train_on, "val", channels, recordings_df=recordings_df, cache_dir=cache_dir, channel_stats_path=channel_stats_path)
    train_records = group_by_record(train_arrays)
    val_records = group_by_record(val_arrays)

    class_counts = np.bincount(train_arrays["labels"], minlength=2).astype(np.float32)
    class_weights = torch.from_numpy(len(train_arrays["labels"]) / (2 * class_counts)).float().to(device)
    print(f"Poids de classe (SC-train) : {class_weights.tolist()}")

    optimizer = torch.optim.Adam(model.parameters(), lr=config["lr"])

    best_val_macro_f1 = float("-inf")
    best_epoch = None
    best_state = None
    epochs_without_improvement = 0

    if weights_path.exists() and not force:
        # Reprise à chaud après une interruption externe (voir ci-dessus):
        # on repart des meilleurs poids déjà trouvés, pas de zéro.
        # L'état de l'optimiseur (momentum Adam) n'est PAS restauré (simplification
        # assumée, Adam se réadapte plutot vite), mais aucun entraînement n'est perdu
        print(f"Reprise à partir du checkpoint partiel trouvé ({weights_path})...")
        model.load_state_dict(torch.load(weights_path, map_location=device))
        warm_start_metrics = run_epoch(model, val_records, device, class_weights, config["clip_grad_norm"], optimizer=None)
        best_val_macro_f1 = warm_start_metrics["macro_f1"]
        best_epoch = 0
        best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        print(f"  Point de départ : macro-F1 validation = {best_val_macro_f1:.4f}")
    else:
        print(f"Pas de checkpoint pour {MODEL_NAME}/{channels}/{train_on} - entraînement...")

    for epoch in range(1, config["n_epochs"] + 1):
        train_metrics = run_epoch(model, train_records, device, class_weights, config["clip_grad_norm"], optimizer=optimizer)
        val_metrics = run_epoch(model, val_records, device, class_weights, config["clip_grad_norm"], optimizer=None)
        print(
            f"[{epoch}/{config['n_epochs']}] train loss={train_metrics['loss']:.4f} macro_f1={train_metrics['macro_f1']:.4f} | "
            f"val loss={val_metrics['loss']:.4f} macro_f1={val_metrics['macro_f1']:.4f}"
        )

        if val_metrics["macro_f1"] > best_val_macro_f1:
            best_val_macro_f1 = val_metrics["macro_f1"]
            best_epoch = epoch
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            epochs_without_improvement = 0
            torch.save(best_state, weights_path)  # sauvegarde IMMÉDIATE, voir le commentaire plus haut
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


def evaluate_mamba(
    model,
    channels: str,
    eval_on: str,
    device: str,
    cache_dir: Path = DEFAULT_CACHE_DIR,
    channel_stats_path: Path = DEFAULT_CHANNEL_STATS_PATH,
    recordings_df=None,
) -> dict:
    arrays = get_split_arrays(eval_on, "test", channels, recordings_df=recordings_df, cache_dir=cache_dir, channel_stats_path=channel_stats_path)
    records = group_by_record(arrays)
    return run_epoch(model, records, device, class_weights=None, clip_grad_norm=0.0, optimizer=None)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--channels", default="eeg_only,eog_only,eeg_eog", help="Configs de canaux à entraîner/évaluer, séparées par des virgules")
    parser.add_argument("--force", action="store_true", help="Réentraîne même si un checkpoint existe déjà")
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()

    if args.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA introuvable - mamba_ssm nécessite un GPU (voir docstring du module).")

    for channels in args.channels.split(","):
        print(f"\n=== Mamba / {channels} ===")
        model = train_mamba(channels, args.device, force=args.force)

        for eval_on in EVAL_SETS:
            metrics = evaluate_mamba(model, channels, eval_on, args.device)
            print(f"  eval_on={eval_on} : macro_f1={metrics['macro_f1']:.4f} kappa={metrics['kappa']:.4f}")
            row = {
                "model": MODEL_NAME, "channels": channels, "train_on": TRAIN_ON, "eval_on": eval_on,
                **{c: metrics[c] for c in run_experiment.COMPARISON_TABLE_COLUMNS if c not in ("model", "channels", "train_on", "eval_on")},
            }
            run_experiment.append_to_comparison_table(row)


if __name__ == "__main__":
    main()
