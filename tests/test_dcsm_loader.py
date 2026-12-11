"""Tests for src/sleep_rem/data/dcsm_loader.py.

Fichiers HDF5/texte FACTICES construits dans tmp_path (pytest), même esprit que
test_edf_loader.py pour find_hypnogram_path(): Pas besoin du vrai sous-ensemble
DCSM téléchargé (voir scripts/10_fetch_dcsm_subset.py, ~1 Go/sujet) pour ces
tests, seule la logique de parsing/conversion/segmentation est vérifiée ici, sur
des signaux synthétiques dont on connaît la valeur exacte attendue
"""

from pathlib import Path

import h5py
import numpy as np
import pytest

from sleep_rem.config import EPOCH_LEN, FS_HZ
from sleep_rem.data.dcsm_loader import (
    DCSM_CHANNEL_NAMES,
    MICROVOLTS_TO_VOLTS,
    blocks_to_epoch_labels,
    load_dcsm_record,
    parse_hypnogram_ids,
)


def _write_hypnogram_ids(path: Path, blocks: list[tuple[float, float, str]]) -> None:
    with open(path, "w", encoding="utf-8") as f:
        for onset, duration, stage in blocks:
            f.write(f"{onset},{duration},{stage}\n")


def _write_fake_subject(
    subject_dir: Path,
    native_fs: int,
    duration_sec: float,
    channel_values: dict[str, float],
    blocks: list[tuple[float, float, str]],
) -> None:
    """
    Construit un faux sujet DCSM: `psg.h5` avec des canaux à valeur
    CONSTANTE (en µV, comme les vrais fichiers, voir MICROVOLTS_TO_VOLTS) et
    `hypnogram.ids`. Une valeur constante (plutôt qu'un signal aléatoire)
    permet de vérifier exactement la valeur attendue après rééchantillonnage/
    conversion d'unité, sans ambiguité sur ce qu'on devrait observer
    """
    subject_dir.mkdir(parents=True, exist_ok=True)
    n_samples = int(duration_sec * native_fs)

    with h5py.File(subject_dir / "psg.h5", "w") as f:
        f.attrs["sample_rate"] = native_fs
        f.attrs["date"] = "UNKNOWN"
        channels = f.create_group("channels")
        for name, value in channel_values.items():
            channels.create_dataset(name, data=np.full(n_samples, value, dtype=np.float32))

    _write_hypnogram_ids(subject_dir / "hypnogram.ids", blocks)


def test_parse_hypnogram_ids_reads_onset_duration_stage(tmp_path: Path) -> None:
    path = tmp_path / "hypnogram.ids"
    _write_hypnogram_ids(path, [(0.0, 60.0, "W"), (60.0, 30.0, "REM")])

    blocks = parse_hypnogram_ids(path)

    assert blocks == [(0.0, 60.0, "W"), (60.0, 30.0, "REM")]


def test_blocks_to_epoch_labels_splits_multi_epoch_blocks() -> None:
    """
    Un bloc de 60s doit donner 2 sous-époques de 30s, meme logique que
    edf_loader.py::segment_epochs() pour les blocs d'annotation Sleep-EDF
    (voir test_edf_loader.py), mais pour le format texte "onset,duration,stade"
    de DCSM plutôt que les annotations EDF+.
    """
    blocks = [(0.0, 60.0, "W"), (60.0, 30.0, "REM")]
    native_fs = 100
    n_samples_native = 90 * native_fs  # 90s de signal disponible, assez pour les 3 sous-époques

    stage_labels, onsets_sec = blocks_to_epoch_labels(blocks, n_samples_native, native_fs)

    # Traduit vers la convention EXACTE de Sleep-EDF (pas "W"/"REM" bruts), pour
    # pouvoir réutiliser STAGE_TO_BINARY/trim_wake_buffer() sans les modifier
    assert stage_labels == ["Sleep stage W", "Sleep stage W", "Sleep stage R"]
    assert onsets_sec == [0.0, 30.0, 60.0]


def test_blocks_to_epoch_labels_drops_unmapped_stage() -> None:
    """
    Un stade qu'on ne sait pas mapper (exemple: artefact) doit être ignoré, pas
    deviné ni planter, meme idée que STAGE_TO_BINARY pour "Sleep stage ?" du
    côté Sleep-EDF
    """
    blocks = [(0.0, 30.0, "ARTIFACT"), (30.0, 30.0, "N1")]

    stage_labels, onsets_sec = blocks_to_epoch_labels(blocks, n_samples_native=60 * 100, native_fs=100)

    assert stage_labels == ["Sleep stage 1"]
    assert onsets_sec == [30.0]


def test_blocks_to_epoch_labels_drops_epoch_exceeding_signal_length() -> None:
    """
    Garde-fou: Une sous-époque qui dépasserait la fin RÉELLE du
    signal (par exemple un hypnogramme légèrement plus long que le signal effectivement
    enregistré) ne doit pas être générée, même esprit que la vérification de
    bornes dans edf_loader.py::segment_epochs()
    """
    blocks = [(0.0, 60.0, "W")]  # 2 sous-epoques attendues si le signal était assez long
    n_samples_native = 45 * 100  # mais le signal ne fait que 45s, pas 60s

    stage_labels, onsets_sec = blocks_to_epoch_labels(blocks, n_samples_native, native_fs=100)

    assert stage_labels == ["Sleep stage W"]  # seule la 1ère sous-époque (0-30s) tient dans le signal
    assert onsets_sec == [0.0]


def test_load_dcsm_record_converts_microvolts_to_volts(tmp_path: Path) -> None:
    """
    Le bug d'unité trouvé et corrigé empiriquement (voir le commentaire sur
    MICROVOLTS_TO_VOLTS dans dcsm_loader.py:
    Sans cette conversion, tous les modèles s'effondraient vers un comportement dégénéré).
    Utilise native_fs == FS_HZ pour que le rééchantillonnage soit un no-op exact (aucun
    artefact de filtrage possible), ce qui permet une égalité stricte plutôt
    qu'une tolérance numérique large
    """
    subject_dir = tmp_path / "fake_subject"
    channel_values = {"F4-M1": 100.0, "O2-M1": -50.0, "E1-M2": 25.0}  # µV
    blocks = [(0.0, 30.0, "W"), (30.0, 30.0, "REM")]
    _write_fake_subject(subject_dir, native_fs=FS_HZ, duration_sec=60.0, channel_values=channel_values, blocks=blocks)

    epochs = load_dcsm_record(subject_dir)

    assert epochs["signals"].shape == (2, len(DCSM_CHANNEL_NAMES), EPOCH_LEN)
    for i, name in enumerate(DCSM_CHANNEL_NAMES):
        expected_volts = channel_values[name] * MICROVOLTS_TO_VOLTS
        assert np.allclose(epochs["signals"][:, i, :], expected_volts, atol=1e-9)


def test_load_dcsm_record_preserves_channel_order_through_resampling(tmp_path: Path) -> None:
    """
    Vérifie, cette fois AVEC un vrai rééchantillonnage (native_fs=200, donc
    FS_HZ/native_fs = 1/2), que l'ordre des canaux dans `signals` correspond
    bien à DCSM_CHANNEL_NAMES, pas à un autre ordre (exemple: l'ordre interne du
    fichier HDF5).
    Valeurs constantes par canal, DISTINCTES, pour détecter sans
    ambiguïté un éventuel mélange de canaux
    """
    subject_dir = tmp_path / "fake_subject"
    native_fs = 200
    channel_values = {"F4-M1": 100.0, "O2-M1": -50.0, "E1-M2": 25.0}
    # W, W, N2, N2, REM, W (180s = 6 époques de 30s)
    blocks = [(0.0, 60.0, "W"), (60.0, 60.0, "N2"), (120.0, 30.0, "REM"), (150.0, 30.0, "W")]
    _write_fake_subject(subject_dir, native_fs=native_fs, duration_sec=180.0, channel_values=channel_values, blocks=blocks)

    epochs = load_dcsm_record(subject_dir)

    # Buffer de Wake par défaut (30 min = 60 époques) >> les 6 époques
    # disponibles ici -> clamping, tout est conservé (voir
    # test_trim_wake_buffer_clamps_when_not_enough_wake_available dans
    # test_edf_loader.py pour le même comportement sur Sleep-EDF)
    assert epochs["signals"].shape == (6, len(DCSM_CHANNEL_NAMES), EPOCH_LEN)
    assert list(epochs["stage_labels"]) == [
        "Sleep stage W", "Sleep stage W", "Sleep stage 2", "Sleep stage 2", "Sleep stage R", "Sleep stage W",
    ]
    assert list(epochs["labels_bin"]) == [0, 0, 0, 0, 1, 0]

    # Tolérance large (filtre anti-repliement de resample_poly), mais assez
    # serrée pour détecter un canal mélangé ou le bug d'unité µV/V.
    for i, name in enumerate(DCSM_CHANNEL_NAMES):
        expected_volts = channel_values[name] * MICROVOLTS_TO_VOLTS
        assert epochs["signals"][:, i, :].mean() == pytest.approx(expected_volts, abs=1e-6)


def test_load_dcsm_record_applies_wake_buffer_trim(tmp_path: Path) -> None:
    """
    Vérifie que le trim de Wake (WAKE_BUFFER_MIN, voir config.py) est bien
    appliqué, pas seulement "branché mais toujours en situation de clamp" comme
    dans les 2 tests précédents:
    70 époques de Wake (35 min, plus que le buffer de 30 min) suivies de 4 epochs
    de sommeil doivent être raccourcies à 60 Wake (le buffer) + 4 sommeil = 64,
    pas les 74 d'origine
    """
    subject_dir = tmp_path / "fake_subject"
    n_wake_epochs, n_sleep_epochs = 70, 4
    duration_sec = (n_wake_epochs + n_sleep_epochs) * 30.0
    blocks = [(0.0, n_wake_epochs * 30.0, "W"), (n_wake_epochs * 30.0, n_sleep_epochs * 30.0, "N2")]
    _write_fake_subject(subject_dir, native_fs=FS_HZ, duration_sec=duration_sec, channel_values={"F4-M1": 1.0, "O2-M1": 1.0, "E1-M2": 1.0}, blocks=blocks)

    epochs = load_dcsm_record(subject_dir)

    assert len(epochs["labels_bin"]) == 64  # 60 (buffer) + 4 (sommeil), pas 74
    assert list(epochs["stage_labels"][-4:]) == ["Sleep stage 2"] * 4


def test_load_dcsm_record_raises_on_missing_channel(tmp_path: Path) -> None:
    """
    Si un canal requis (voir DCSM_CHANNEL_NAMES) est absent du fichier HDF5,
    on veut une erreur claire qui nomme le canal manquant, pas un KeyError
    obscure venant de h5py
    """
    subject_dir = tmp_path / "fake_subject"
    # "E1-M2" manquant volontairement.
    _write_fake_subject(
        subject_dir, native_fs=FS_HZ, duration_sec=60.0,
        channel_values={"F4-M1": 1.0, "O2-M1": 1.0},
        blocks=[(0.0, 30.0, "W"), (30.0, 30.0, "REM")],
    )

    with pytest.raises(ValueError, match="E1-M2"):
        load_dcsm_record(subject_dir)
