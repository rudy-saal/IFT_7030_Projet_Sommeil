"""Tests for scripts/preprocess.py (partie 1 : construction de recordings.parquet).

Ce test appelle la VRAIE fonction qui écrit dans data/metadata/recordings.parquet
(le fichier réel du projet, pas un fichier temporaire), c'est voulu: c'est
exactement ce que fait le script en production, et réécrire ce fichier à chaque
exécution du test est sans danger (le résultat est déterministe, calculé à partir
du dataset qui ne change pas).
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

# scripts/ n'est pas un package Python importable normalement (pas de __init__.py,
# ce sont des outils en ligne de commande autonomes), on ajoute son dossier au
# chemin de recherche de Python juste pour ce test, afin de pouvoir appeler
# directement sa fonction plutôt que de lancer un sous-processus
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from preprocess import build_and_save_recordings_index, cache_all_records, compute_and_save_channel_stats  # noqa: E402

from sleep_rem.data.composition import load_recordings_index  # noqa: E402


def test_build_and_save_recordings_index_round_trips(dataset_root: Path) -> None:
    """Construit et sauvegarde recordings.parquet, puis le relit depuis le disque
    pour vérifier que ce qui a été écrit est bien ce qu'on voulait écrire, un
    format comme parquet peut en théorie changer des types de données en route
    (ex. int -> float), ce test l'attraperait."""
    out_path = build_and_save_recordings_index()

    assert out_path.exists()

    reloaded = pd.read_parquet(out_path)
    assert len(reloaded) == 197
    assert list(reloaded.columns) == [
        "record_id",
        "dataset",
        "subject_id",
        "night",
        "condition",
        "psg_path",
        "hyp_path",
        "split",
    ]
    assert reloaded["dataset"].value_counts().to_dict() == {"SC": 153, "ST": 44}
    assert reloaded["condition"].isnull().sum() == 153  # Toutes les nuits SC
    assert reloaded["condition"].notnull().sum() == 44  # Toutes les nuits ST


def test_build_and_save_recordings_index_stores_relative_paths(dataset_root: Path) -> None:
    """Correction du 2026-11-19 (review de Mathieu, point 6): recordings.parquet
    est versionné dans git, donc il ne doit JAMAIS contenir le chemin absolu local
    de la machine qui l'a généré (ça planterait chez un coéquipier après un `git
    pull`). On vérifie ici directement sur le fichier brut (sans passer par
    load_recordings_index(), qui elle recombine exprès avec dataset_root) que les
    chemins stockés sont bien relatifs."""
    out_path = build_and_save_recordings_index()

    reloaded = pd.read_parquet(out_path)
    assert not Path(reloaded.iloc[0]["psg_path"]).is_absolute()
    assert not Path(reloaded.iloc[0]["hyp_path"]).is_absolute()


def test_compute_and_save_channel_stats_on_real_sc_train(tmp_path: Path, dataset_root: Path) -> None:
    """Ajouté le 2026-11-19 (point 1 de la review de Mathieu): Calcule les vraies
    statistiques de normalisation sur le vrai cache SC-train, et vérifie des
    propriétés de bon sens plutôt que des valeurs exactes (qui dépendraient de
    détails d'implémentation de mne/l'ordre de float32, fragile à tester au
    chiffre près)

    out_path pointe vers tmp_path (pas le vrai data/metadata/channel_stats.json),
    contrairement à test_build_and_save_recordings_index_round_trips: Le vrai
    fichier de stats est déjà régénéré directement via `python scripts/preprocess.py`
    (voir README), pas besoin que CE test l'écrase à chaque exécution de la suite
    """
    index = load_recordings_index()  # a besoin du vrai recordings.parquet + dataset_root
    cache_dir = Path(__file__).resolve().parents[1] / "data" / "processed"
    out_path = tmp_path / "channel_stats.json"

    compute_and_save_channel_stats(index, cache_dir, out_path)

    assert out_path.exists()
    stats = pd.read_json(out_path, typ="series")
    assert len(stats["mean"]) == 3  # 3 canaux: EEG Fpz-Cz, EEG Pz-Oz, EOG horizontal
    assert len(stats["std"]) == 3
    assert all(s > 0 for s in stats["std"])  # un écart-type nul signalerait un bug (canal constant)


def test_cache_all_records_writes_valid_npz(tmp_path: Path, sc_sample: dict) -> None:
    """Met en cache UNE nuit (le même échantillon SC utilisé depuis le Jalon 1)
    dans un dossier temporaire, et vérifie le contenu du .npz produit : les bonnes
    clés, signals en float32 (pas float64, pour l'espace disque), et une forme
    cohérente avec ce qu'on connaît déjà de cet échantillon (841 époques après
    trim_wake_buffer, voir le Jalon 1)."""
    index = pd.DataFrame(
        [
            {
                "record_id": "SC4001E",
                "dataset": "SC",
                "psg_path": sc_sample["psg_path"],
                "hyp_path": sc_sample["hyp_path"],
            }
        ]
    )

    cache_all_records(index, cache_dir=tmp_path)

    out_path = tmp_path / "SC4001E.npz"
    assert out_path.exists()

    cached = np.load(out_path)
    assert set(cached.keys()) == {"signals", "labels_bin", "stage_labels", "onsets_sec", "sfreq"}
    assert cached["signals"].dtype == np.float32
    assert cached["signals"].shape == (841, 3, 3000)
    assert len(cached["labels_bin"]) == 841


def test_cache_all_records_skips_already_cached_files(tmp_path: Path, sc_sample: dict) -> None:
    """Un 2e appel sur le même enregistrement, sans --force, ne doit PAS
    re-exécuter build_record_arrays() (ça reparserait l'EDF pour rien), on le
    vérifie en corrompant volontairement le fichier .npz existant avec un contenu
    différent : si cache_all_records() le réécrivait quand même, notre valeur
    factice disparaîtrait."""
    index = pd.DataFrame(
        [
            {
                "record_id": "SC4001E",
                "dataset": "SC",
                "psg_path": sc_sample["psg_path"],
                "hyp_path": sc_sample["hyp_path"],
            }
        ]
    )
    cache_dir = tmp_path
    cache_dir.mkdir(exist_ok=True)

    # Fichier .npz factice avec un contenu reconnaissable, différent du vrai résultat
    fake_labels = np.array([0, 1, 1])
    np.savez_compressed(
        cache_dir / "SC4001E.npz",
        signals=np.zeros((3, 3, 3000), dtype=np.float32),
        labels_bin=fake_labels,
        stage_labels=np.array(["Sleep stage W", "Sleep stage R", "Sleep stage R"]),
        onsets_sec=np.array([0, 30, 60]),
        sfreq=100.0,
    )

    cache_all_records(index, cache_dir=cache_dir, force=False)

    cached = np.load(cache_dir / "SC4001E.npz")
    assert np.array_equal(cached["labels_bin"], fake_labels)  # pas écrasé


def test_cache_all_records_force_overwrites_existing_cache(tmp_path: Path, sc_sample: dict) -> None:
    """Avec force=True, le fichier .npz factice DOIT être écrasé par le vrai résultat"""
    index = pd.DataFrame(
        [
            {
                "record_id": "SC4001E",
                "dataset": "SC",
                "psg_path": sc_sample["psg_path"],
                "hyp_path": sc_sample["hyp_path"],
            }
        ]
    )
    cache_dir = tmp_path
    cache_dir.mkdir(exist_ok=True)
    np.savez_compressed(cache_dir / "SC4001E.npz", labels_bin=np.array([0]))

    cache_all_records(index, cache_dir=cache_dir, force=True)

    cached = np.load(cache_dir / "SC4001E.npz")
    assert len(cached["labels_bin"]) == 841  # le vrai résultat, pas le [0] factice
