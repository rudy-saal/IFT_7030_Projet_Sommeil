"""Tests for src/sleep_rem/data/splits.py."""

from pathlib import Path

import pandas as pd

from sleep_rem.data.recordings_index import build_recordings_index
from sleep_rem.data.splits import _assign_subjects_to_splits, split_sc_by_subject, split_st_by_condition


def test_assign_subjects_to_splits_covers_everyone_exactly_once() -> None:
    """Sur 100 sujets factices, vérifie que la répartition est proche des
    fractions demandées ET que chaque sujet est assigné à EXACTEMENT un split."""
    subject_ids = list(range(100))
    mapping = _assign_subjects_to_splits(subject_ids, train_frac=0.7, val_frac=0.15, test_frac=0.15, seed=42)

    assert set(mapping.keys()) == set(subject_ids)  # personne oublié, personne en trop
    counts = pd.Series(mapping.values()).value_counts().to_dict()
    assert counts == {"train": 70, "val": 15, "test": 15}


def test_assign_subjects_to_splits_is_deterministic() -> None:
    """La même graine doit toujours donner le même résultat - sinon on ne pourrait
    pas reproduire exactement le même split d'une exécution à l'autre, ni entre
    coéquipiers."""
    subject_ids = list(range(50))
    mapping_1 = _assign_subjects_to_splits(subject_ids, 0.7, 0.15, 0.15, seed=42)
    mapping_2 = _assign_subjects_to_splits(subject_ids, 0.7, 0.15, 0.15, seed=42)

    assert mapping_1 == mapping_2


def test_assign_subjects_to_splits_handles_few_subjects() -> None:
    """Cas limite : seulement 3 sujets - ne doit pas planter, et les 3 doivent
    quand même être assignés quelque part (même si les proportions exactes ne
    peuvent pas être respectées parfaitement avec si peu de sujets)."""
    mapping = _assign_subjects_to_splits([1, 2, 3], train_frac=0.7, val_frac=0.15, test_frac=0.15, seed=42)

    assert set(mapping.keys()) == {1, 2, 3}
    assert set(mapping.values()) <= {"train", "val", "test"}


def test_split_sc_by_subject_keeps_all_nights_of_a_subject_together() -> None:
    """2 nuits du même sujet SC doivent toujours recevoir le MÊME split - c'est
    le point entier de grouper par sujet plutôt que par nuit."""
    recordings_df = pd.DataFrame(
        {
            "record_id": ["SC4001E", "SC4002E", "SC4011E"],
            "dataset": ["SC", "SC", "SC"],
            "subject_id": [0, 0, 1],  # sujet 0 a 2 nuits, sujet 1 en a 1
            "night": [1, 2, 1],
        }
    )

    result = split_sc_by_subject(recordings_df, seed=42)

    split_subject_0 = result[result["subject_id"] == 0]["split"]
    assert split_subject_0.nunique() == 1  # une seule valeur de split pour les 2 nuits du sujet 0


def test_split_sc_by_subject_ignores_non_sc_rows() -> None:
    """Les lignes ST ne doivent pas se faire assigner un split par cette
    fonction - c'est le travail de split_st_by_condition()."""
    recordings_df = pd.DataFrame(
        {
            "record_id": ["SC4001E", "ST7011J"],
            "dataset": ["SC", "ST"],
            "subject_id": [0, 1],
            "night": [1, 1],
        }
    )

    result = split_sc_by_subject(recordings_df, seed=42)

    assert pd.isnull(result[result["dataset"] == "ST"]["split"]).all()


def test_split_st_by_condition_assigns_test_to_all_st_rows() -> None:
    """Toutes les lignes ST doivent recevoir split="test", peu importe leur
    condition (placebo ou temazepam) - les deux servent de jeu de généralisation."""
    recordings_df = pd.DataFrame(
        {
            "record_id": ["ST7011J", "ST7012J", "SC4001E"],
            "dataset": ["ST", "ST", "SC"],
            "condition": ["placebo", "temazepam", None],
        }
    )

    result = split_st_by_condition(recordings_df)

    assert (result[result["dataset"] == "ST"]["split"] == "test").all()
    assert pd.isnull(result[result["dataset"] == "SC"]["split"]).all()  # pas touché


def test_splits_on_real_dataset_no_subject_spans_two_splits(dataset_root: Path) -> None:
    """Bout à bout sur le vrai dataset : LE garde-fou anti-fuite le plus important -
    aucun sujet SC ne doit apparaître dans plus d'un split. Vérifie aussi que les
    3 sujets à une seule nuit (13, 36, 52) sont bien assignés quelque part, et que
    les proportions SC sont raisonnablement proches de 70/15/15."""
    index = build_recordings_index(dataset_root)
    index = split_sc_by_subject(index, seed=42)
    index = split_st_by_condition(index)

    assert not index["split"].isnull().any()  # chaque ligne (SC et ST) a un split

    sc_rows = index[index["dataset"] == "SC"]
    splits_per_subject = sc_rows.groupby("subject_id")["split"].nunique()
    assert (splits_per_subject == 1).all()  # LE garde-fou anti-fuite

    for single_night_subject in (13, 36, 52):
        assert single_night_subject in sc_rows["subject_id"].values

    # Proportions par NUIT (pas par sujet, puisque 3 sujets n'ont qu'une nuit) -
    # on tolère un écart raisonnable plutôt qu'une égalité exacte, 153 nuits ne se
    # divise pas exactement en 70/15/15.
    night_counts = sc_rows["split"].value_counts()
    assert 95 <= night_counts.get("train", 0) <= 115  # ~70% de 153 ≈ 107
    assert 15 <= night_counts.get("val", 0) <= 35  # ~15% de 153 ≈ 23
    assert 15 <= night_counts.get("test", 0) <= 35

    assert (index[index["dataset"] == "ST"]["split"] == "test").all()
