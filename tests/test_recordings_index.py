"""Tests for src/sleep_rem/data/recordings_index.py.

Comme pour find_hypnogram_path() au Jalon 1, on teste la logique de découverte
avec des fichiers FACTICES (tmp_path, hors ligne) pour la structure du résultat,
et on vérifie les VRAIS comptes (153/44, etc.) sur le vrai dataset séparément.
"""

from pathlib import Path

import pandas as pd

from sleep_rem.data.recordings_index import discover_sc_records, discover_st_records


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
