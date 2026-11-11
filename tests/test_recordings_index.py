"""Tests for src/sleep_rem/data/recordings_index.py.

Comme pour find_hypnogram_path() au Jalon 1, on teste la logique de découverte
avec des fichiers FACTICES (tmp_path, hors ligne) pour la structure du résultat,
et on vérifie les VRAIS comptes (153/44, etc.) sur le vrai dataset séparément.
"""

from pathlib import Path

import pandas as pd
import pytest

from sleep_rem.data.recordings_index import (
    RECORDINGS_INDEX_COLUMNS,
    assign_st_condition,
    build_recordings_index,
    discover_sc_records,
    discover_st_records,
    load_sc_subject_table,
    load_st_subject_table,
)


def test_discover_sc_records_on_fake_files(tmp_path: Path) -> None:
    """2 nuits factices pour 2 sujets différents - vérifie que subject_id/night
    sont correctement extraits du nom de fichier, et que record_id/dataset/
    psg_path/hyp_path sont remplis correctement."""
    sc_dir = tmp_path / "sleep-cassette"
    sc_dir.mkdir()
    (sc_dir / "SC4001E0-PSG.edf").touch()
    (sc_dir / "SC4001EC-Hypnogram.edf").touch()
    (sc_dir / "SC4022E0-PSG.edf").touch()  # sujet 2, nuit 2 (positions [3:5]="02", [5]="2")
    (sc_dir / "SC4022EJ-Hypnogram.edf").touch()

    df = discover_sc_records(tmp_path)

    assert len(df) == 2
    assert set(df["dataset"]) == {"SC"}
    assert set(df["record_id"]) == {"SC4001E", "SC4022E"}

    row_4001 = df[df["record_id"] == "SC4001E"].iloc[0]
    assert row_4001["subject_id"] == 0  # "SC4001E0" -> positions [3:5] = "00"
    assert row_4001["night"] == 1  # position [5] = "1"
    assert row_4001["psg_path"] == sc_dir / "SC4001E0-PSG.edf"
    assert row_4001["hyp_path"] == sc_dir / "SC4001EC-Hypnogram.edf"

    row_4022 = df[df["record_id"] == "SC4022E"].iloc[0]
    assert row_4022["subject_id"] == 2  # "SC4022E0" -> positions [3:5] = "02"
    assert row_4022["night"] == 2  # position [5] = "2"


def test_discover_st_records_on_fake_files(tmp_path: Path) -> None:
    """Même vérification côté Sleep Telemetry - préfixe d'étude différent ("ST7"
    au lieu de "SC4") mais mêmes positions pour sujet/nuit."""
    st_dir = tmp_path / "sleep-telemetry"
    st_dir.mkdir()
    (st_dir / "ST7011J0-PSG.edf").touch()
    (st_dir / "ST7011JP-Hypnogram.edf").touch()

    df = discover_st_records(tmp_path)

    assert len(df) == 1
    row = df.iloc[0]
    assert row["dataset"] == "ST"
    assert row["subject_id"] == 1  # "ST7011J0" -> positions [3:5] = "01"
    assert row["night"] == 1  # position [5] = "1"
    assert row["record_id"] == "ST7011J"


def test_discover_sc_records_matches_expected_counts_on_real_dataset(dataset_root: Path) -> None:
    """Sur le vrai dataset : exactement 153 nuits, réparties sur 78 sujets uniques
    (confirmé au Jalon 0 - certains sujets n'ont qu'une seule nuit)."""
    df = discover_sc_records(dataset_root)

    assert len(df) == 153
    assert df["subject_id"].nunique() == 78
    # aucune valeur manquante dans aucune colonne - sinon un fichier aurait été mal parsé
    assert not df.isnull().any().any()


def test_discover_st_records_matches_expected_counts_on_real_dataset(dataset_root: Path) -> None:
    """Sur le vrai dataset : exactement 44 nuits (22 sujets x 2 nuits), avec les
    ids de sujets déjà confirmés au Jalon 0 (trous à 3 et 23, commence à 1)."""
    df = discover_st_records(dataset_root)

    assert len(df) == 44
    expected_subject_ids = [1, 2, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 24]
    assert sorted(df["subject_id"].unique()) == expected_subject_ids
    # chaque sujet doit avoir exactement 2 nuits (1 et 2)
    nights_per_subject = df.groupby("subject_id")["night"].apply(lambda s: sorted(s.tolist()))
    assert (nights_per_subject == pd.Series([[1, 2]] * 22, index=nights_per_subject.index)).all()


def test_load_sc_subject_table_matches_jalon0_findings(dataset_root: Path) -> None:
    """Reconfirme en code testé ce que scripts/00_inspect_subject_xls.py avait
    découvert manuellement au Jalon 0 : 153 lignes, 78 sujets uniques, 3 sujets
    à une seule nuit."""
    df = load_sc_subject_table(dataset_root)

    assert len(df) == 153
    assert df["subject"].nunique() == 78
    assert list(df.columns) == ["subject", "night", "age", "sex (F=1)", "LightsOff"]

    nights_per_subject = df.groupby("subject").size()
    single_night_subjects = sorted(nights_per_subject[nights_per_subject == 1].index.tolist())
    assert single_night_subjects == [13, 36, 52]


def test_load_st_subject_table_matches_jalon0_findings(dataset_root: Path) -> None:
    """Reconfirme en code testé la lecture spéciale (en-tête fusionné) découverte
    au Jalon 0 : 22 sujets, placebo_night/temazepam_night toujours complémentaires."""
    df = load_st_subject_table(dataset_root)

    assert len(df) == 22
    assert list(df.columns) == [
        "subject",
        "age",
        "sex",
        "placebo_night",
        "placebo_lights_off",
        "temazepam_night",
        "temazepam_lights_off",
    ]
    # placebo_night + temazepam_night doit toujours valoir 3 (c'est-à-dire {1,2})
    assert (df["placebo_night"] + df["temazepam_night"] == 3).all()


def test_assign_st_condition_normal_case() -> None:
    """Cas simple à la main : 1 sujet, nuit 1 = placebo, nuit 2 = temazepam."""
    st_records_df = pd.DataFrame({"subject_id": [1, 1], "night": [1, 2]})
    st_subjects_df = pd.DataFrame({"subject": [1], "placebo_night": [1], "temazepam_night": [2]})

    result = assign_st_condition(st_records_df, st_subjects_df)

    assert result.set_index("night")["condition"].to_dict() == {1: "placebo", 2: "temazepam"}


def test_assign_st_condition_raises_on_missing_subject() -> None:
    """Un sujet présent dans les fichiers EDF mais absent de ST-subjects.xls doit
    lever une erreur claire, pas produire une ligne avec condition=NaN silencieuse."""
    st_records_df = pd.DataFrame({"subject_id": [1, 2], "night": [1, 1]})
    st_subjects_df = pd.DataFrame({"subject": [1], "placebo_night": [1], "temazepam_night": [2]})  # sujet 2 absent

    with pytest.raises(ValueError, match="2"):
        assign_st_condition(st_records_df, st_subjects_df)


def test_assign_st_condition_raises_on_inconsistent_night_number() -> None:
    """Si le numéro de nuit d'un enregistrement ne correspond NI à placebo_night
    NI à temazepam_night pour son sujet, c'est une incohérence dans les données -
    on ne doit pas deviner silencieusement une condition au hasard."""
    st_records_df = pd.DataFrame({"subject_id": [1, 1], "night": [1, 3]})  # nuit 3 n'existe pas pour ce sujet
    st_subjects_df = pd.DataFrame({"subject": [1], "placebo_night": [1], "temazepam_night": [2]})

    with pytest.raises(ValueError):
        assign_st_condition(st_records_df, st_subjects_df)


def test_assign_st_condition_on_real_dataset(dataset_root: Path) -> None:
    """Bout à bout sur le vrai dataset : 44 nuits, exactement 22 placebo + 22
    temazepam, aucune valeur manquante."""
    st_records_df = discover_st_records(dataset_root)
    st_subjects_df = load_st_subject_table(dataset_root)

    result = assign_st_condition(st_records_df, st_subjects_df)

    assert len(result) == 44
    assert result["condition"].value_counts().to_dict() == {"placebo": 22, "temazepam": 22}
    assert not result["condition"].isnull().any()


def test_build_recordings_index_on_real_dataset(dataset_root: Path) -> None:
    """Bout à bout complet : 197 nuits, bonnes colonnes, condition seulement
    remplie pour ST, record_id unique (aucune collision entre préfixes SC/ST)."""
    index = build_recordings_index(dataset_root)

    assert len(index) == 197
    assert list(index.columns) == RECORDINGS_INDEX_COLUMNS
    assert index["record_id"].nunique() == 197  # aucun doublon

    sc_rows = index[index["dataset"] == "SC"]
    st_rows = index[index["dataset"] == "ST"]
    assert len(sc_rows) == 153
    assert len(st_rows) == 44
    assert sc_rows["condition"].isnull().all()  # pas de condition pour SC
    assert not st_rows["condition"].isnull().any()  # toujours une condition pour ST
