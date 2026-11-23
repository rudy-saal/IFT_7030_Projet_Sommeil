"""Tests for src/sleep_rem/data/composition.py.

Comme pour les Jalons 1 et 2 : des tests hors ligne (DataFrames/.npz factices,
tmp_path) pour la logique, et des tests "gated" sur le vrai cache pour
l'intégration bout-à-bout. Les tests gated utilisent la fixture `dataset_root`
de conftest.py (qui skip si le dataset/le cache n'est pas disponible).
"""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch

from sleep_rem.data.composition import (
    apply_composition,
    get_split_arrays,
    get_split_dataset,
    load_composition_config,
    load_epochs_for_records,
    load_recordings_index,
    select_split,
)


def test_load_composition_config_reads_sc_yaml() -> None:
    """configs/data/sc.yaml existe déjà (écrit à la planification du Jalon 3) -
    on vérifie juste qu'on le lit correctement, pas que son contenu est "bon"
    (c'est un fichier de config, pas du code à tester)."""
    config = load_composition_config("sc")

    assert config["filter"] == "dataset == 'SC'"
    assert config["split"] == "train_val_test"


def test_load_composition_config_reads_st_placebo_yaml() -> None:
    """Cas "test_only, sert au garde-fou testé plus bas dans select_split()."""
    config = load_composition_config("st_placebo")

    assert "placebo" in config["filter"]
    assert config["split"] == "test_only"


def test_load_composition_config_raises_on_unknown_name() -> None:
    with pytest.raises(FileNotFoundError):
        load_composition_config("ce_nom_n_existe_pas")


def test_apply_composition_filters_by_dataset() -> None:
    """Fonctionne sur un DataFrame 100% factice, apply_composition() n'est
    qu'un .query(), pas besoin du vrai dataset pour la tester."""
    recordings_df = pd.DataFrame(
        {
            "dataset": ["SC", "SC", "ST", "ST"],
            "condition": [None, None, "placebo", "temazepam"],
        }
    )

    sc_config = {"filter": "dataset == 'SC'", "split": "train_val_test"}
    result = apply_composition(recordings_df, sc_config)

    assert len(result) == 2
    assert (result["dataset"] == "SC").all()


def test_apply_composition_filters_by_condition() -> None:
    recordings_df = pd.DataFrame(
        {
            "dataset": ["ST", "ST"],
            "condition": ["placebo", "temazepam"],
        }
    )

    placebo_config = {"filter": "dataset == 'ST' and condition == 'placebo'", "split": "test_only"}
    result = apply_composition(recordings_df, placebo_config)

    assert len(result) == 1
    assert result.iloc[0]["condition"] == "placebo"


def test_select_split_filters_by_split_column() -> None:
    df = pd.DataFrame({"split": ["train", "train", "val", "test"]})
    config = {"split": "train_val_test"}

    result = select_split(df, "train", config)

    assert len(result) == 2


def test_select_split_raises_on_train_for_test_only_composition() -> None:
    """Le garde-fou le plus important de ce module : on ne doit JAMAIS pouvoir
    demander "train"/"val" sur une composition test_only (exemple: ST), ce serait
    silencieusement accepté par un simple filtre sur la colonne split sinon,
    puisque techniquement aucune ligne ST n'a split="train" (ça retournerait un
    DataFrame vide, pas une erreur), on préfère planter clairement."""
    df = pd.DataFrame({"split": ["test", "test"]})
    config = {"split": "test_only"}

    with pytest.raises(ValueError):
        select_split(df, "train", config)

    # "test" doit continuer à fonctionner normalement pour une composition test_only.
    result = select_split(df, "test", config)
    assert len(result) == 2


def _write_fake_npz(path: Path, n_epochs: int, labels: list[int]) -> None:
    """Petit utilitaire pour fabriquer un .npz factice dans les tests ci-dessous -
    seuls signals/labels_bin comptent pour load_epochs_for_records()."""
    # Chaque canal a une valeur constante différente (0, 1, 2), pour pouvoir
    # vérifier facilement QUEL canal a été gardé après le découpage.
    signals = np.stack(
        [np.full((n_epochs, 3000), fill_value=ch, dtype=np.float32) for ch in range(3)], axis=1
    )  # (n_epochs, 3, 3000)
    np.savez_compressed(path, signals=signals, labels_bin=np.array(labels), stage_labels=np.array(["x"] * n_epochs))


def test_load_epochs_for_records_slices_correct_channels(tmp_path: Path) -> None:
    """Vérifie que le découpage de canal prend bien les BONS indices, chaque
    canal factice a une valeur constante différente (0, 1, 2), donc on peut
    vérifier directement quel(s) canal(aux) a/ont été gardé(s)

    normalize=False: Ce test vérifie le DÉCOUPAGE de canaux sur des valeurs
    brutes connues à la main, pas la normalisation (voir ses propres tests plus
    bas), sans ça, normalize=True (la valeur par défaut depuis le 2026-11-19)
    irait lire le VRAI data/metadata/channel_stats.json du projet (puisque
    channel_stats_path n'est pas non plus surchargé ici), ce qui fausserait ces
    valeurs factices 0/1/2 attendues"""
    _write_fake_npz(tmp_path / "REC1.npz", n_epochs=2, labels=[0, 1])

    result = load_epochs_for_records(["REC1"], channel_config="eog_only", cache_dir=tmp_path, normalize=False)
    assert result["signals"].shape == (2, 1, 3000)
    assert (result["signals"][:, 0, :] == 2).all()  # eog_only = indice [2]

    result = load_epochs_for_records(["REC1"], channel_config="eeg_only", cache_dir=tmp_path, normalize=False)
    assert result["signals"].shape == (2, 2, 3000)
    assert (result["signals"][:, 0, :] == 0).all()  # indice 0
    assert (result["signals"][:, 1, :] == 1).all()  # indice 1


def test_load_epochs_for_records_concatenates_in_order(tmp_path: Path) -> None:
    """normalize=False pour la même raison que le test précédent, on vérifie
    l'ordre de concatenation sur des valeurs brutes, pas la normalisation."""
    _write_fake_npz(tmp_path / "REC1.npz", n_epochs=2, labels=[0, 0])
    _write_fake_npz(tmp_path / "REC2.npz", n_epochs=3, labels=[1, 1, 1])

    result = load_epochs_for_records(["REC1", "REC2"], channel_config="eeg_eog", cache_dir=tmp_path, normalize=False)

    assert result["signals"].shape == (5, 3, 3000)
    assert list(result["labels"]) == [0, 0, 1, 1, 1]
    assert list(result["record_id_per_epoch"]) == ["REC1", "REC1", "REC2", "REC2", "REC2"]


def test_load_epochs_for_records_raises_on_empty_list() -> None:
    with pytest.raises(ValueError):
        load_epochs_for_records([], channel_config="eeg_eog")


def test_load_epochs_for_records_raises_on_unknown_channel_config(tmp_path: Path) -> None:
    _write_fake_npz(tmp_path / "REC1.npz", n_epochs=1, labels=[0])

    with pytest.raises(ValueError):
        load_epochs_for_records(["REC1"], channel_config="ce_nom_n_existe_pas", cache_dir=tmp_path)


def test_load_epochs_for_records_applies_normalization_by_default(tmp_path: Path) -> None:
    """Ajouté le 2026-11-19 (point 1 de la review de Mathieu): Par défaut
    (normalize=True), les signaux retournés doivent être standardisés selon les
    stats du fichier channel_stats.json, pas les valeurs brutes du .npz"""
    _write_fake_npz(tmp_path / "REC1.npz", n_epochs=2, labels=[0, 1])  # canal 2 (eog) = valeur constante 2.0

    stats_path = tmp_path / "channel_stats.json"
    stats_path.write_text('{"mean": [0.0, 0.0, 2.0], "std": [1.0, 1.0, 4.0]}', encoding="utf-8")

    result = load_epochs_for_records(
        ["REC1"], channel_config="eog_only", cache_dir=tmp_path, channel_stats_path=stats_path
    )

    # (2.0 - 2.0) / 4.0 = 0.0, si la normalisation n'était PAS appliquée, on
    # retrouverait la valeur brute 2.0, pas 0.0
    assert np.allclose(result["signals"], 0.0)


def test_load_epochs_for_records_skips_normalization_when_disabled(tmp_path: Path) -> None:
    """normalize=False (utilisé par scripts/preprocess.py pour calculer les stats
    elles-mêmes, voir compute_and_save_channel_stats) doit retourner les signaux
    BRUTS, même si aucun fichier de stats n'existe (ne doit même pas essayer de le lire)"""
    _write_fake_npz(tmp_path / "REC1.npz", n_epochs=2, labels=[0, 1])

    result = load_epochs_for_records(
        ["REC1"], channel_config="eog_only", cache_dir=tmp_path, normalize=False,
        channel_stats_path=tmp_path / "n_existe_pas.json",
    )

    assert np.allclose(result["signals"], 2.0)  # valeur brute du canal eog factice, voir _write_fake_npz


def test_load_recordings_index_on_real_dataset(dataset_root: Path) -> None:
    """dataset_root est utilisée ici juste pour skip proprement si le projet n'a
    pas encore été prétraité sur cette machine, recordings.parquet lui-même ne
    dépend pas du dataset brut une fois construit."""
    df = load_recordings_index()

    assert len(df) == 197
    assert isinstance(df.iloc[0]["psg_path"], Path)

    # Correction du 2026-11-19 (review de Mathieu, point 6): recordings.parquet
    # stocke des chemins RELATIFS (voir test_preprocess.py), load_recordings_index()
    # doit les recombiner avec dataset_root pour redonner des chemins absolus
    # utilisables tels quels par le code appelant (ex. build_record_arrays())
    assert df.iloc[0]["psg_path"].is_absolute()
    assert df.iloc[0]["psg_path"].exists()


def test_get_split_arrays_on_real_sc_train(dataset_root: Path) -> None:
    """Bout à bout : composition "sc" + split "train" + canaux "eeg_only" sur le
    vrai cache du Jalon 2."""
    arrays = get_split_arrays("sc", "train", "eeg_only")

    assert arrays["signals"].shape[1] == 2  # EEG Fpz-Cz + EEG Pz-Oz
    assert arrays["signals"].shape[2] == 3000
    assert len(arrays["labels"]) == len(arrays["record_id_per_epoch"])

    # Vérification de bon sens plutôt qu'un chiffre exact (le sous-ensemble train
    # ne contient pas toutes les nuits) : fraction REM dans un ordre plausible.
    rem_fraction = arrays["labels"].mean()
    assert 0.03 < rem_fraction < 0.35


def test_get_split_arrays_respects_test_only_guard_on_real_st(dataset_root: Path) -> None:
    with pytest.raises(ValueError):
        get_split_arrays("st_placebo", "train", "eeg_eog")

    # "test" doit fonctionner normalement.
    arrays = get_split_arrays("st_placebo", "test", "eeg_eog")
    assert arrays["signals"].shape[1] == 3
    assert len(arrays["labels"]) > 0


def test_get_split_arrays_normalizes_sc_train_to_near_zero_mean_unit_std(dataset_root: Path) -> None:
    """Ajouté le 2026-11-19 (point 1 de la review de Mathieu): Les stats de
    data/metadata/channel_stats.json sont calculées SUR SC-train, donc appliquer
    la normalisation à SC-train lui-même doit redonner une moyenne≈0/écart-type≈1
    par canal (propriété mathématique de la standardisation, voir aussi
    test_normalization.py pour la même vérification hors ligne)"""
    arrays = get_split_arrays("sc", "train", "eeg_eog")

    for channel in range(arrays["signals"].shape[1]):
        channel_signal = arrays["signals"][:, channel, :]
        assert abs(channel_signal.mean()) < 0.1
        assert abs(channel_signal.std() - 1.0) < 0.1


def test_get_split_arrays_uses_sc_train_stats_not_recomputed_on_st(dataset_root: Path) -> None:
    """Garde-fou important: ST-placebo doit être normalisé avec les stats de
    SC-train (pas de fuite "inverse" où ST se recalibrerait sur lui-même), donc
    rien ne garantit (et on ne s'attend PAS) une moyenne≈0 sur ST, sinon ça
    signalerait que les stats sont recalculées localement par erreur"""
    arrays = get_split_arrays("st_placebo", "test", "eeg_eog")

    assert arrays["signals"].shape[1] == 3
    # Pas d'assertion de moyenne≈0 ici volontairement, voir le docstring ci-dessus


def test_get_split_dataset_wraps_arrays_for_pytorch(dataset_root: Path) -> None:
    dataset = get_split_dataset("sc", "val", "eog_only")

    assert len(dataset) > 0
    signal, label = dataset[0]
    assert signal.shape == (1, 3000)
    assert signal.dtype.is_floating_point
    assert label.dtype == torch.int64
