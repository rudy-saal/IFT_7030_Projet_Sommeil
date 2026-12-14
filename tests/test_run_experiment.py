"""Tests for scripts/run_experiment.py

Comme pour test_preprocess.py: scripts/ n'est pas un package importable normalement,
on ajoute son dossier au chemin de recherche pour appeler directement ses fonctions.

Stratégie de test (voir aussi le docstring du module testé) :
  - Fonctions pures (channel_names_for, checkpoint_dir_for, append_to_comparison_table) :
    tests hors ligne simples
  - Dispatch "torch" (train_or_load_model/evaluate): On substitue get_split_dataset()
    par des données synthétiques minuscules (monkeypatch), pour tester le VRAI
    AttnSleep + le VRAI train_torch_model de Mathieu sans dépendre du cache réel ni
    du GPU, rapide, tourne sur n'importe quelle machine
  - Dispatch "classical": Piste A (Rudy) n'est pas commencée au moment d'écrire ces
    tests (features/classical_features.py et training/train_classical.py sont encore
    des stubs TODO), on substitue des versions FACTICES minimales pour vérifier que
    le reste de run_experiment.py (lecture de config, registre, checkpoint) fonctionne
    correctement sans attendre que Rudy ait terminé
  - Un seul test "gated" (dataset_root réel) pour prouver que le VRAI pipeline
    composition.py -> registre -> train_torch_model -> metrics.py fonctionne de bout
    en bout via CE script précisément (pas juste via scripts/02_train_attnsleep_poc.py)
"""

import json
import pickle
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import run_experiment # noqa: E402

from sleep_rem.config import CHANNEL_CONFIGS # noqa: E402
from sleep_rem.data.composition import SleepEpochsDataset # noqa: E402
from sleep_rem.models.registry import REGISTRY # noqa: E402


def test_channel_names_for_matches_channel_configs() -> None:
    assert run_experiment.channel_names_for("eog_only") == ["EOG horizontal"]
    assert run_experiment.channel_names_for("eeg_only") == ["EEG Fpz-Cz", "EEG Pz-Oz"]
    assert run_experiment.channel_names_for("eeg_eog") == ["EEG Fpz-Cz", "EEG Pz-Oz", "EOG horizontal"]


def test_checkpoint_dir_for_is_deterministic(tmp_path: Path) -> None:
    """2 appels avec les MÊMES arguments doivent donner le MÊME dossier (c'est ce
    qui permet de retrouver un checkpoint déjà fait), et 2 combinaisons différentes
    doivent donner 2 dossiers différents"""
    dir_a = run_experiment.checkpoint_dir_for("attnsleep", "eeg_eog", "sc", runs_dir=tmp_path)
    dir_b = run_experiment.checkpoint_dir_for("attnsleep", "eeg_eog", "sc", runs_dir=tmp_path)
    dir_c = run_experiment.checkpoint_dir_for("attnsleep", "eog_only", "sc", runs_dir=tmp_path)

    assert dir_a == dir_b
    assert dir_a != dir_c


def test_append_to_comparison_table_creates_file_with_header(tmp_path: Path) -> None:
    table_path = tmp_path / "comparison_table.csv"
    row = {
        "model": "attnsleep", "channels": "eeg_eog", "train_on": "sc", "eval_on": "sc",
        "macro_f1": 0.85, "rem_precision": 0.6, "rem_recall": 0.9, "rem_f1": 0.7, "kappa": 0.7, "accuracy": 0.9,
    }

    run_experiment.append_to_comparison_table(row, comparison_table_path=table_path)

    table = pd.read_csv(table_path)
    assert len(table) == 1
    assert table.iloc[0]["model"] == "attnsleep"
    assert list(table.columns) == run_experiment.COMPARISON_TABLE_COLUMNS


def test_append_to_comparison_table_replaces_existing_combo(tmp_path: Path) -> None:
    """Un 2e appel pour la MÊME combinaison (model, channels, train_on, eval_on) doit
    REMPLACER la ligne existante, pas en ajouter une 2e, sinon le tableau
    accumulerait des lignes obsolètes à chaque rerun du même run_experiment.py"""
    table_path = tmp_path / "comparison_table.csv"
    base_row = {
        "model": "attnsleep", "channels": "eeg_eog", "train_on": "sc", "eval_on": "sc",
        "macro_f1": 0.5, "rem_precision": 0.5, "rem_recall": 0.5, "rem_f1": 0.5, "kappa": 0.5, "accuracy": 0.5,
    }
    run_experiment.append_to_comparison_table(base_row, comparison_table_path=table_path)

    updated_row = {**base_row, "macro_f1": 0.9}  # même combinaison, meilleur score (ex. après --force)
    run_experiment.append_to_comparison_table(updated_row, comparison_table_path=table_path)

    table = pd.read_csv(table_path)
    assert len(table) == 1  # pas 2
    assert table.iloc[0]["macro_f1"] == 0.9


def test_append_to_comparison_table_keeps_rows_sorted(tmp_path: Path) -> None:
    """Ajouté le 2026-11-29 (centralisation des résultats en équipe): Le fichier est
    maintenant suivi par git et partagé, donc l'ORDRE des lignes doit être déterministe
    (tri par model/channels/train_on/eval_on) peu importe dans quel ordre les lignes
    ont été ajoutées - sinon 2 coéquipiers qui ajoutent des lignes différentes
    produiraient des diffs Git qui se chevauchent pour rien"""
    table_path = tmp_path / "comparison_table.csv"

    def make_row(model: str, channels: str) -> dict:
        return {
            "model": model, "channels": channels, "train_on": "sc", "eval_on": "sc",
            "macro_f1": 0.5, "rem_precision": 0.5, "rem_recall": 0.5, "rem_f1": 0.5, "kappa": 0.5, "accuracy": 0.5,
        }

    # Ajoutées volontairement dans le désordre alphabétique
    run_experiment.append_to_comparison_table(make_row("xgboost", "eeg_eog"), comparison_table_path=table_path)
    run_experiment.append_to_comparison_table(make_row("attnsleep", "eog_only"), comparison_table_path=table_path)
    run_experiment.append_to_comparison_table(make_row("attnsleep", "eeg_eog"), comparison_table_path=table_path)

    table = pd.read_csv(table_path)

    assert list(zip(table["model"], table["channels"])) == [
        ("attnsleep", "eeg_eog"),
        ("attnsleep", "eog_only"),
        ("xgboost", "eeg_eog"),
    ]


def test_train_or_load_model_skips_existing_checkpoint(tmp_path: Path) -> None:
    """Si un checkpoint existe déjà pour (model, channels, train_on), train_or_load_model
    doit le CHARGER plutôt que de relancer un entraînement (qui dépendrait du vrai
    dataset), vérifié en comparant les poids chargés aux poids sauvegardés"""
    runs_dir = tmp_path / "runs"
    ckpt_dir = run_experiment.checkpoint_dir_for("attnsleep", "eog_only", "sc", runs_dir=runs_dir)
    ckpt_dir.mkdir(parents=True)

    fake_model = REGISTRY["attnsleep"](in_channels=1)
    torch.save(fake_model.state_dict(), ckpt_dir / "model.pt")

    config = run_experiment.load_model_config("attnsleep")

    effective_config = run_experiment.make_effective_checkpoint_config(
        model_name="attnsleep",
        channels="eog_only",
        train_on="sc",
        config=config,
    )

    (ckpt_dir / "config.json").write_text(
        json.dumps(effective_config),
        encoding="utf-8",
    )

    (ckpt_dir / "selection.json").write_text(
        json.dumps({
            "selection_split": "val",
            "selection_metric": "macro_f1",
            "best_epoch": 1,
            "best_val_macro_f1": 0.5,
        }),
        encoding="utf-8",
    )

    loaded_model, family, in_channels = run_experiment.train_or_load_model(
        "attnsleep", "eog_only", "sc", device="cpu", force=False, epochs_override=None, runs_dir=runs_dir
    )

    assert family == "torch"
    assert in_channels == 1
    for (_, p_a), (_, p_b) in zip(fake_model.named_parameters(), loaded_model.named_parameters()):
        assert torch.equal(p_a, p_b)


def _fake_sleep_epochs_dataset(n_epochs: int, in_channels: int, seed: int) -> SleepEpochsDataset:
    """Dataset synthétique minuscule, juste assez réaliste (bonne forme, labels 0/1
    équilibrés) pour que l'entraînement tourne sans planter, pas destiné à produire
    de bonnes métriques, juste à vérifier le branchement"""
    rng = np.random.default_rng(seed)
    signals = rng.normal(size=(n_epochs, in_channels, 3000)).astype(np.float32)
    labels = np.array(([0, 1] * (n_epochs // 2 + 1))[:n_epochs], dtype=np.int64)
    return SleepEpochsDataset(signals, labels)


def test_train_or_load_model_torch_family_trains_and_checkpoints(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Teste le chemin d'entraînement complet de la famille "torch" avec des données
    synthétiques (pas besoin du vrai dataset/GPU), utilise le VRAI AttnSleep et le
    VRAI train_torch_model (Mathieu), seul get_split_dataset() est substitué"""
    monkeypatch.setattr(
        run_experiment,
        "get_split_dataset",
        lambda data_config_name, split, channel_config, **kwargs: _fake_sleep_epochs_dataset(
            n_epochs=20 if split == "train" else 10, in_channels=len(CHANNEL_CONFIGS[channel_config]), seed=1
        ),
    )
    runs_dir = tmp_path / "runs"

    model, family, in_channels = run_experiment.train_or_load_model(
        "attnsleep", "eog_only", "sc", device="cpu", force=False, epochs_override=1, runs_dir=runs_dir
    )

    assert family == "torch"
    assert in_channels == 1
    ckpt_dir = run_experiment.checkpoint_dir_for("attnsleep", "eog_only", "sc", runs_dir=runs_dir)
    assert (ckpt_dir / "model.pt").exists()
    assert (ckpt_dir / "config.json").exists()

    with open(ckpt_dir / "config.json", encoding="utf-8") as f:
        saved_config = json.load(f)

    assert saved_config["params"]["n_epochs"] == 1

    assert saved_config["checkpoint_selection"] == "best_val_macro_f1"

    selection_path = ckpt_dir / "selection.json"
    assert selection_path.exists()

    with open(selection_path, encoding="utf-8") as f:
        selection = json.load(f)

    assert selection["selection_split"] == "val"
    assert selection["selection_metric"] == "macro_f1"
    assert selection["best_epoch"] == 1
    assert 0.0 <= selection["best_val_macro_f1"] <= 1.0


def test_evaluate_torch_family_returns_full_metrics_dict(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(
        run_experiment, "get_split_dataset", lambda *a, **kw: _fake_sleep_epochs_dataset(16, 1, seed=7)
    )
    model = REGISTRY["attnsleep"](in_channels=1)

    metrics = run_experiment.evaluate(model, "torch", "eog_only", "sc", device="cpu")

    assert set(metrics) >= {
        "macro_f1", "rem_precision", "rem_recall", "rem_f1", "kappa", "accuracy", "confusion_matrix"
    }


class _FakeClassicalEstimator:
    """Au niveau module (pas imbriquée dans un test): Un objet pickle-able doit être
    importable par son nom qualifié complet, une classe définie à l'intérieur d'une
    fonction ne l'est pas, exactement comme un vrai estimateur scikit-learn (celui
    que Rudy écrira) serait défini au niveau module de classical.py, pas imbriqué"""

    def fit(self, X, y):
        self.fitted_on_n_samples = len(y)
        return self


def test_train_or_load_model_classical_family_dispatch(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Teste la logique de dispatch "classical" dans train_or_load_model (lecture de
    config, registre, sauvegarde du checkpoint) en isolation, avec des versions,
    FACTICES minimales de features/classical_features.py et training/train_classical.py
    ça permet de vérifier le reste de train_or_load_model()
    sans dépendre de la vraie extraction de features (plus lent, pas le but ici).

    build_feature_matrix() ne prend plus qu'un seul argument (`signals`) depuis que
    Rudy a retiré le paramètre channel_config, devenu inutile, voir
    classical_features.py::extract_features()."""

    def fake_build_feature_matrix(signals):
        return signals.mean(axis=(1, 2)).reshape(-1, 1) # matrice 2D factice minimale

    def fake_fit_classical(model, X, y):
        return model.fit(X, y)

    monkeypatch.setitem(REGISTRY, "fake_classical", lambda in_channels, random_state=None: _FakeClassicalEstimator())
    monkeypatch.setattr(
        run_experiment,
        "get_split_arrays",
        lambda data_config_name, split, channel_config, **kwargs: {
            "signals": np.zeros((8, len(CHANNEL_CONFIGS[channel_config]), 3000), dtype=np.float32),
            "labels": np.array([0, 1, 0, 1, 0, 1, 0, 1]),
        },
    )
    monkeypatch.setattr("sleep_rem.features.classical_features.build_feature_matrix", fake_build_feature_matrix, raising=False)
    monkeypatch.setattr("sleep_rem.training.train_classical.fit_classical", fake_fit_classical, raising=False)
    monkeypatch.setattr(
        run_experiment,
        "load_model_config",
        lambda name: {"family": "classical", "registry_name": "fake_classical", "params": {}},
    )

    runs_dir = tmp_path / "runs"
    model, family, in_channels = run_experiment.train_or_load_model(
        "fake_classical_model", "eeg_only", "sc", device="cpu", force=False, epochs_override=None, runs_dir=runs_dir
    )

    assert family == "classical"
    assert isinstance(model, _FakeClassicalEstimator)
    assert model.fitted_on_n_samples == 8

    ckpt_dir = run_experiment.checkpoint_dir_for("fake_classical_model", "eeg_only", "sc", runs_dir=runs_dir)
    assert (ckpt_dir / "model.pkl").exists()
    with open(ckpt_dir / "model.pkl", "rb") as f:
        reloaded = pickle.load(f)
    assert isinstance(reloaded, _FakeClassicalEstimator)

    # Simulate an incompatible checkpoint configuration.
    (ckpt_dir / "config.json").write_text(
        '{"incompatible": true}',
        encoding="utf-8",
    )

    # --force must bypass the compatibility check and retrain.
    retrained_model, retrained_family, _ = run_experiment.train_or_load_model(
        "fake_classical_model",
        "eeg_only",
        "sc",
        device="cpu",
        force=True,
        runs_dir=runs_dir,
    )

    assert retrained_family == "classical"
    assert isinstance(retrained_model, _FakeClassicalEstimator)
    assert retrained_model.fitted_on_n_samples == 8

    # The new checkpoint must contain the correct configuration.
    with open(ckpt_dir / "config.json", encoding="utf-8") as f:
        saved_config = json.load(f)

    expected_config = run_experiment.make_effective_checkpoint_config(
        model_name="fake_classical_model",
        channels="eeg_only",
        train_on="sc",
        config=run_experiment.load_model_config("fake_classical_model"),
    )

    assert "checkpoint_selection" not in expected_config
    assert not (ckpt_dir / "selection.json").exists()

    assert saved_config == expected_config


def test_run_experiment_real_attnsleep_end_to_end(dataset_root: Path, tmp_path: Path) -> None:
    """Preuve d'intégration sur la VRAI cache (gated, skip si le dataset n'est pas
    prétraité sur cette machine): composition.py -> registre -> train_torch_model
    -> metrics.py fonctionnent ensemble via CE script, pas juste via
    scripts/02_train_attnsleep_poc.py. epochs_override=1 pour rester rapide"""
    device = "cuda" if torch.cuda.is_available() else "cpu"
    runs_dir = tmp_path / "runs"

    model, family, in_channels = run_experiment.train_or_load_model(
        "attnsleep", "eog_only", "sc", device=device, force=True, epochs_override=1, runs_dir=runs_dir
    )
    assert family == "torch"
    assert in_channels == 1

    metrics = run_experiment.evaluate(model, family, "eog_only", "sc", device=device)
    assert metrics["macro_f1"] > 0.0

    table_path = tmp_path / "comparison_table.csv"
    row = {
        "model": "attnsleep", "channels": "eog_only", "train_on": "sc", "eval_on": "sc",
        **{k: metrics[k] for k in run_experiment.COMPARISON_TABLE_COLUMNS if k in metrics},
    }
    run_experiment.append_to_comparison_table(row, comparison_table_path=table_path)
    assert table_path.exists()


def test_effective_checkpoint_config_applies_epochs_override() -> None:
    """CLI epoch overrides must be saved without modifying the YAML config."""
    config = {
        "family": "torch",
        "registry_name": "attnsleep",
        "params": {
            "lr": 1.0e-3,
            "batch_size": 128,
            "n_epochs": 50,
        },
    }

    effective = run_experiment.make_effective_checkpoint_config(
        model_name="attnsleep",
        channels="eeg_eog",
        train_on="sc",
        config=config,
        epochs_override=2,
    )

    assert effective["model"] == "attnsleep"
    assert effective["channels"] == "eeg_eog"
    assert effective["train_on"] == "sc"
    assert effective["params"]["n_epochs"] == 2
    assert effective["checkpoint_selection"] == "best_val_macro_f1"

    # The original configuration must remain unchanged.
    assert config["params"]["n_epochs"] == 50


def test_train_or_load_model_rejects_changed_epochs(tmp_path: Path) -> None:
    """A changed epoch override must invalidate an existing checkpoint."""
    runs_dir = tmp_path / "runs"

    ckpt_dir = run_experiment.checkpoint_dir_for(
        "attnsleep", "eog_only", "sc", runs_dir=runs_dir
    )
    ckpt_dir.mkdir(parents=True)

    # The checkpoint was trained with one epoch.
    config = run_experiment.load_model_config("attnsleep")

    saved_config = run_experiment.make_effective_checkpoint_config(
        model_name="attnsleep",
        channels="eog_only",
        train_on="sc",
        config=config,
        epochs_override=1,
    )

    (ckpt_dir / "config.json").write_text(
        json.dumps(saved_config),
        encoding="utf-8",
    )

    # Only existence matters: rejection must happen before loading weights.
    (ckpt_dir / "model.pt").touch()

    # Requesting two epochs must be rejected.
    with pytest.raises(RuntimeError, match="--force"):
        run_experiment.train_or_load_model(
            "attnsleep",
            "eog_only",
            "sc",
            device="cpu",
            epochs_override=2,
            runs_dir=runs_dir,
        )


def test_train_or_load_model_rejects_missing_checkpoint_config(
    tmp_path: Path,
) -> None:
    """Existing weights without config.json must require --force."""
    runs_dir = tmp_path / "runs"

    ckpt_dir = run_experiment.checkpoint_dir_for(
        "attnsleep", "eog_only", "sc", runs_dir=runs_dir
    )
    ckpt_dir.mkdir(parents=True)

    (ckpt_dir / "model.pt").touch()

    with pytest.raises(RuntimeError, match="--force"):
        run_experiment.train_or_load_model(
            "attnsleep",
            "eog_only",
            "sc",
            device="cpu",
            runs_dir=runs_dir,
        )


def test_predict_torch_on_loader_returns_correct_predictions() -> None:
    """Verify predictions across batches without accessing real data."""

    class SignModel(torch.nn.Module):
        def forward(self, x):
            values = x[:, 0, 0]
            return torch.stack([-values, values], dim=1)

    signals = torch.tensor([
        [[2.0]],
        [[-1.0]],
        [[3.0]],
    ])

    labels = torch.tensor([1, 0, 1])

    dataset = torch.utils.data.TensorDataset(signals, labels)

    loader = torch.utils.data.DataLoader(
        dataset,
        batch_size=2,
        shuffle=False,
    )

    model = SignModel()

    y_true, y_pred = run_experiment.predict_torch_on_loader(
        model,
        loader,
        device="cpu",
    )

    np.testing.assert_array_equal(y_true, [1, 0, 1])
    np.testing.assert_array_equal(y_pred, [1, 0, 1])

    assert not model.training


def test_train_torch_select_best_restores_best_weights(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The best validation model must be restored after training."""

    model = torch.nn.Linear(1, 1, bias=False)

    with torch.no_grad():
        model.weight.fill_(0.0)

    train_loader = object()
    val_loader = object()
    loss_fn = object()
    optimizer = object()
    scheduler = object()

    training_calls = []

    def fake_train(**kwargs):
        assert kwargs["model"] is model
        assert kwargs["optimizer"] is optimizer
        assert kwargs["scheduler"] is scheduler
        assert kwargs["n_epochs"] == 1

        training_calls.append(kwargs)

        # Simulate the model changing at every epoch.
        with torch.no_grad():
            model.weight.add_(1.0)

    def fake_predict(model_arg, loader_arg, device):
        assert model_arg is model
        assert loader_arg is val_loader

        epoch = int(model.weight.item())

        return np.array([1]), np.array([epoch])

    def fake_metrics(y_true, y_pred):
        scores = {
            1: 0.4,
            2: 0.9,
            3: 0.3,
        }

        return {"macro_f1": scores[int(y_pred[0])]}

    monkeypatch.setattr(run_experiment, "train_torch_model", fake_train)
    monkeypatch.setattr(run_experiment, "predict_torch_on_loader", fake_predict)
    monkeypatch.setattr(run_experiment, "compute_metrics", fake_metrics)

    result = run_experiment.train_torch_select_best(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        loss_fn=loss_fn,
        optimizer=optimizer,
        scheduler=scheduler,
        n_epochs=3,
        device="cpu",
    )

    assert len(training_calls) == 3

    assert result["best_epoch"] == 2
    assert result["best_val_macro_f1"] == pytest.approx(0.9)

    # The final training epoch reached weight=3.
    # The selected checkpoint must restore weight=2.
    assert model.weight.item() == pytest.approx(2.0)


def test_runner_selects_best_from_val_and_saves_weights(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Select on validation only and save the best, not final, weights."""

    runs_dir = tmp_path / "runs"

    config = {
        "family": "torch",
        "registry_name": "fake_torch",
        "params": {
            "lr": 1.0e-3,
            "batch_size": 2,
            "n_epochs": 3,
        },
    }

    monkeypatch.setattr(
        run_experiment,
        "load_model_config",
        lambda name: config,
    )

    model = torch.nn.Linear(1, 1, bias=False)

    with torch.no_grad():
        model.weight.fill_(0.0)

    # Verify that the model is moved before optimizer construction.
    move_events = []

    original_to = model.to

    def tracked_to(*args, **kwargs):
        move_events.append("model.to")
        return original_to(*args, **kwargs)

    monkeypatch.setattr(model, "to", tracked_to)

    original_adam = torch.optim.Adam

    def checked_adam(parameters, *args, **kwargs):
        assert move_events, (
            "The model must be moved to its device before "
            "constructing the optimizer."
        )

        optimizer = original_adam(parameters, *args, **kwargs)

        # The optimizer must reference the model's current parameters.
        model_params = list(model.parameters())
        optimizer_params = [
            param
            for group in optimizer.param_groups
            for param in group["params"]
        ]

        assert len(optimizer_params) == len(model_params)
        assert all(
            any(param is model_param for model_param in model_params)
            for param in optimizer_params
        )

        return optimizer

    monkeypatch.setattr(torch.optim, "Adam", checked_adam)

    monkeypatch.setitem(
        REGISTRY,
        "fake_torch",
        lambda in_channels: model,
    )

    train_dataset = _fake_sleep_epochs_dataset(4, 1, seed=10)
    val_dataset = _fake_sleep_epochs_dataset(4, 1, seed=20)

    requested_splits = []

    def fake_get_split_dataset(data_config_name, split, channel_config, **kwargs):
        assert data_config_name == "sc"
        assert channel_config == "eog_only"

        requested_splits.append(split)

        if split == "train":
            return train_dataset

        if split == "val":
            return val_dataset

        pytest.fail(f"Unexpected dataset split: {split}")

    monkeypatch.setattr(
        run_experiment,
        "get_split_dataset",
        fake_get_split_dataset,
    )

    training_calls = []

    def fake_train(**kwargs):
        assert kwargs["n_epochs"] == 1
        assert kwargs["train_loader"].dataset is train_dataset
        assert kwargs["val_loader"].dataset is val_dataset

        training_calls.append(kwargs)

        with torch.no_grad():
            kwargs["model"].weight.add_(1.0)

    def fake_predict(model_arg, loader_arg, device):
        assert loader_arg.dataset is val_dataset

        epoch = int(model_arg.weight.item())

        return np.array([1]), np.array([epoch])

    def fake_metrics(y_true, y_pred):
        scores = {
            1: 0.4,
            2: 0.9,
            3: 0.3,
        }

        return {"macro_f1": scores[int(y_pred[0])]}

    monkeypatch.setattr(run_experiment, "train_torch_model", fake_train)
    monkeypatch.setattr(run_experiment, "predict_torch_on_loader", fake_predict)
    monkeypatch.setattr(run_experiment, "compute_metrics", fake_metrics)

    trained_model, family, in_channels = run_experiment.train_or_load_model(
        model_name="fake_torch_model",
        channels="eog_only",
        train_on="sc",
        device="cpu",
        runs_dir=runs_dir,
    )

    assert family == "torch"
    assert in_channels == 1

    # Training must never access the test split.
    assert requested_splits == ["train", "val"]
    assert len(training_calls) == 3

    # Best epoch is 2, although training finished at epoch 3.
    assert trained_model.weight.item() == pytest.approx(2.0)

    ckpt_dir = run_experiment.checkpoint_dir_for(
        "fake_torch_model",
        "eog_only",
        "sc",
        runs_dir=runs_dir,
    )

    # Verify the actual file on disk.
    saved_weights = torch.load(
        ckpt_dir / "model.pt",
        map_location="cpu",
        weights_only=True,
    )

    assert saved_weights["weight"].item() == pytest.approx(2.0)

    with open(ckpt_dir / "selection.json", encoding="utf-8") as f:
        selection = json.load(f)

    assert selection["best_epoch"] == 2
    assert selection["best_val_macro_f1"] == pytest.approx(0.9)
    assert selection["selection_split"] == "val"


def test_train_or_load_model_rejects_missing_selection_metadata(
    tmp_path: Path,
) -> None:
    """Torch checkpoints without selection.json must require --force."""

    runs_dir = tmp_path / "runs"

    ckpt_dir = run_experiment.checkpoint_dir_for(
        "attnsleep", "eog_only", "sc", runs_dir=runs_dir
    )
    ckpt_dir.mkdir(parents=True)

    config = run_experiment.load_model_config("attnsleep")

    effective_config = run_experiment.make_effective_checkpoint_config(
        model_name="attnsleep",
        channels="eog_only",
        train_on="sc",
        config=config,
    )

    (ckpt_dir / "config.json").write_text(
        json.dumps(effective_config),
        encoding="utf-8",
    )

    # The weights exist, but selection.json does not.
    (ckpt_dir / "model.pt").touch()

    with pytest.raises(RuntimeError, match="--force"):
        run_experiment.train_or_load_model(
            "attnsleep",
            "eog_only",
            "sc",
            device="cpu",
            runs_dir=runs_dir,
        )


@pytest.mark.parametrize(
    "content",
    [
        "{invalid-json",
        "[]",
        (
            '{"selection_split": "test", "selection_metric": "macro_f1", '
            '"best_epoch": 2, "best_val_macro_f1": 0.8}'
        ),
        (
            '{"selection_split": "val", "selection_metric": "macro_f1", '
            '"best_epoch": 4, "best_val_macro_f1": 0.8}'
        ),
        (
            '{"selection_split": "val", "selection_metric": "macro_f1", '
            '"best_epoch": 2, "best_val_macro_f1": 1.5}'
        ),
    ],
)
def test_validate_checkpoint_selection_rejects_invalid_metadata(
    tmp_path: Path,
    content: str,
) -> None:
    """Invalid selection metadata must require explicit retraining."""

    selection_path = tmp_path / "selection.json"
    selection_path.write_text(content, encoding="utf-8")

    with pytest.raises(RuntimeError, match="--force"):
        run_experiment.validate_checkpoint_selection_metadata(
            selection_path,
            n_epochs=3,
        )
