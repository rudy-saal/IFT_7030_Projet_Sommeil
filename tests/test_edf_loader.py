"""Tests for src/sleep_rem/data/edf_loader.py.

find_hypnogram_path() is tested here with FAKE empty files created in a temporary
folder (pytest's built-in `tmp_path` fixture gives each test its own throwaway
directory, auto-deleted after the test). This means these tests run fully offline,
without needing the real 8.2 GB dataset - they only check the file-NAME-matching
logic, not anything about real EDF content.

TODO (reste à écrire, au fur et à mesure des prochaines étapes du Jalon 1):
- once load_raw_and_annotations/get_channel_data/segment_epochs/trim_wake_buffer/
  build_record_arrays exist, add a real smoke test on the SC sample (via the
  sc_sample fixture from conftest.py): epoch count roughly matches
  recording_duration_sec / 30 minus excluded/trimmed epochs, no off-by-one in
  epoch/annotation alignment.
"""

from pathlib import Path

import pytest

from sleep_rem.data.edf_loader import find_hypnogram_path


def test_find_hypnogram_path_matches_sc_pattern(tmp_path: Path) -> None:
    """Cas réel SC : le scoreur du Hypnogram ("C") diffère du suffixe du PSG ("0")."""
    psg_path = tmp_path / "SC4001E0-PSG.edf"
    hyp_path = tmp_path / "SC4001EC-Hypnogram.edf"
    # On crée juste des fichiers vides - find_hypnogram_path() ne regarde que les
    # NOMS de fichiers, jamais leur contenu, donc le contenu réel n'a pas d'importance ici.
    psg_path.touch()
    hyp_path.touch()

    assert find_hypnogram_path(psg_path) == hyp_path


def test_find_hypnogram_path_matches_st_pattern(tmp_path: Path) -> None:
    """Cas réel ST : le scoreur du Hypnogram ("P") diffère du suffixe du PSG ("0")."""
    psg_path = tmp_path / "ST7011J0-PSG.edf"
    hyp_path = tmp_path / "ST7011JP-Hypnogram.edf"
    psg_path.touch()
    hyp_path.touch()

    assert find_hypnogram_path(psg_path) == hyp_path


def test_find_hypnogram_path_raises_when_no_match(tmp_path: Path) -> None:
    """Si aucun fichier Hypnogram ne correspond, on doit avoir une erreur claire,
    pas un retour silencieux de None ou une liste vide."""
    psg_path = tmp_path / "SC4001E0-PSG.edf"
    psg_path.touch()
    # On ne crée AUCUN fichier Hypnogram dans ce test.

    with pytest.raises(FileNotFoundError):
        find_hypnogram_path(psg_path)


def test_find_hypnogram_path_on_real_sc_sample(sc_sample: dict) -> None:
    """Même logique, mais vérifiée sur les vrais fichiers du dataset (pas des fichiers
    factices) - utilise la fixture sc_sample de conftest.py, qui skip proprement si
    le dataset n'est pas disponible sur cette machine."""
    assert find_hypnogram_path(sc_sample["psg_path"]) == sc_sample["hyp_path"]


def test_find_hypnogram_path_on_real_st_sample(st_sample: dict) -> None:
    """Pareil, côté Sleep Telemetry."""
    assert find_hypnogram_path(st_sample["psg_path"]) == st_sample["hyp_path"]


def test_find_hypnogram_path_raises_when_ambiguous(tmp_path: Path) -> None:
    """Si DEUX fichiers Hypnogram correspondent au même préfixe, on ne doit pas en
    choisir un au hasard - il faut lever une erreur et forcer à investiguer pourquoi."""
    psg_path = tmp_path / "SC4001E0-PSG.edf"
    psg_path.touch()
    (tmp_path / "SC4001EC-Hypnogram.edf").touch()
    (tmp_path / "SC4001EJ-Hypnogram.edf").touch()  # deuxième scoreur, cas ambigu fabriqué

    with pytest.raises(ValueError):
        find_hypnogram_path(psg_path)
