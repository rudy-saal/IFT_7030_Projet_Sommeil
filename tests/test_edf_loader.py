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

import numpy as np

from sleep_rem.config import CHANNEL_NAMES, EPOCH_LEN, EPOCH_SEC, FS_HZ, STAGE_TO_BINARY
from sleep_rem.data.edf_loader import (
    find_hypnogram_path,
    get_channel_data,
    load_raw_and_annotations,
    segment_epochs,
)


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


def test_load_raw_and_annotations_on_real_sc_sample(sc_sample: dict) -> None:
    """Vérifie, sur un vrai fichier, que load_raw_and_annotations() fait bien ce
    qu'on attend: Les bons canaux, la bonne fréquence ET des annotations attachées"""
    raw = load_raw_and_annotations(sc_sample["psg_path"], sc_sample["hyp_path"])

    # On compare les ENSEMBLES de noms de canaux (set(...)), pas les listes
    # directement, parce que l'ordre dans lequel mne retourne les canaux n'est
    # pas forcément le même que l'ordre dans CHANNEL_NAMES, seul le contenu compte ici.
    assert set(raw.ch_names) == set(CHANNEL_NAMES)
    assert raw.info["sfreq"] == FS_HZ
    assert len(raw.annotations) > 0  # le hypnogramme a bien été attaché


def test_get_channel_data_shape_and_order_on_real_sc_sample(sc_sample: dict) -> None:
    """Vérifie la forme du tableau retourné ET que l'ordre des lignes correspond
    bien à l'ordre de CHANNEL_NAMES (pas l'ordre interne de mne)."""
    raw = load_raw_and_annotations(sc_sample["psg_path"], sc_sample["hyp_path"])
    data = get_channel_data(raw, CHANNEL_NAMES)

    # Une ligne par canal demandé, une colonne par échantillon du signal.
    assert data.shape == (len(CHANNEL_NAMES), raw.n_times)

    # Pour vérifier l'ORDRE sans se fier à get_channel_data() elle-même (ce serait
    # circulaire), on redemande chaque canal un par un, individuellement, à mne
    # directement, et on compare à la ligne correspondante de notre résultat.
    for i, channel_name in enumerate(CHANNEL_NAMES):
        single_channel_data = raw.get_data(picks=[channel_name])[0]
        assert np.array_equal(data[i], single_channel_data)


def test_get_channel_data_raises_on_missing_channel(sc_sample: dict) -> None:
    """Si on demande un canal qui n'existe pas dans l'enregistrement, on veut une
    erreur claire qui nomme le canal manquant, et pas un crash obscur venant de mne."""
    raw = load_raw_and_annotations(sc_sample["psg_path"], sc_sample["hyp_path"])

    with pytest.raises(ValueError, match="introuvable"):
        get_channel_data(raw, ["Ce canal n'existe pas"])


def test_segment_epochs_shapes_and_values_on_real_sc_sample(sc_sample: dict) -> None:
    """Vérifie que les 4 tableaux retournés ont des tailles cohérentes entre eux,
    et que leur contenu a du sens (pas de valeurs de label impossibles, etc.)."""
    raw = load_raw_and_annotations(sc_sample["psg_path"], sc_sample["hyp_path"])
    result = segment_epochs(raw)

    n_epochs = len(result["labels_bin"])
    assert n_epochs > 0
    # Les 4 tableaux doivent tous avoir une entrée par époque, sinon, impossible de
    # savoir quel signal correspond à quel label.
    assert result["signals"].shape == (n_epochs, len(CHANNEL_NAMES), EPOCH_LEN)
    assert result["stage_labels"].shape == (n_epochs,)
    assert result["onsets_sec"].shape == (n_epochs,)

    # labels_bin ne doit contenir QUE des 0 et des 1 (jamais autre chose, ex. -1 ou NaN).
    assert set(result["labels_bin"].tolist()) <= {0, 1}

    # Chaque stage_label brut doit être une des clés qu'on sait mapper, si
    # "Sleep stage ?" ou autre chose s'était glissé ici, ce serait un bug.
    assert set(result["stage_labels"].tolist()) <= set(STAGE_TO_BINARY.keys())


def test_segment_epochs_count_matches_manual_count_on_real_sc_sample(sc_sample: dict) -> None:
    """Recalcule, à la main, combien d'époques on devrait obtenir (en comptant
    nous-mêmes les blocs d'annotation mappés), et compare au résultat de la fonction,
    ça permet d'attraper un décalage de 1 (off-by-one) qu'un simple test de "forme"
    ne verrait pas forcément."""
    raw = load_raw_and_annotations(sc_sample["psg_path"], sc_sample["hyp_path"])

    expected_n_epochs = 0
    for duration, stage in zip(raw.annotations.duration, raw.annotations.description):
        if stage in STAGE_TO_BINARY:
            expected_n_epochs += int(round(duration / EPOCH_SEC))

    result = segment_epochs(raw)
    assert len(result["labels_bin"]) == expected_n_epochs


def test_segment_epochs_rem_fraction_is_plausible_on_real_sc_sample(sc_sample: dict) -> None:
    """Vérification de bon sens plutôt qu'un test strict: La littérature sur ce
    type de dataset rapporte environ ~20% d'époques REM. On ne vérifie pas une
    valeur exacte (ça varierait d'un sujet à l'autre), juste que ce n'est pas
    absurde (ex. 0% ou 90%), ce qui indiquerait un bug de mapping des labels."""
    raw = load_raw_and_annotations(sc_sample["psg_path"], sc_sample["hyp_path"])
    result = segment_epochs(raw)

    rem_fraction = result["labels_bin"].mean()  # moyenne de 0/1 = proportion de 1 (REM)
    assert 0.0 < rem_fraction < 0.5


def test_segment_epochs_works_on_real_st_sample(st_sample: dict) -> None:
    """Même chose sur l'échantillon ST - en particulier utile puisqu'on sait (étape 3)
    que le hypnogramme ST s'arrête AVANT la fin du signal (portion finale non
    annotée);
    segment_epochs() ne doit tout simplement rien générer pour cette
    portion-là, sans planter."""
    raw = load_raw_and_annotations(st_sample["psg_path"], st_sample["hyp_path"])
    result = segment_epochs(raw)

    assert len(result["labels_bin"]) > 0
    # La dernière époque générée ne doit jamais dépasser la fin réelle du signal.
    last_epoch_end_sec = result["onsets_sec"][-1] + EPOCH_SEC
    assert last_epoch_end_sec <= raw.n_times / raw.info["sfreq"]


def test_find_hypnogram_path_raises_when_ambiguous(tmp_path: Path) -> None:
    """Si DEUX fichiers Hypnogram correspondent au même préfixe, on ne doit pas en
    choisir un au hasard - il faut lever une erreur et forcer à investiguer pourquoi."""
    psg_path = tmp_path / "SC4001E0-PSG.edf"
    psg_path.touch()
    (tmp_path / "SC4001EC-Hypnogram.edf").touch()
    (tmp_path / "SC4001EJ-Hypnogram.edf").touch()  # deuxième scoreur, cas ambigu fabriqué

    with pytest.raises(ValueError):
        find_hypnogram_path(psg_path)
