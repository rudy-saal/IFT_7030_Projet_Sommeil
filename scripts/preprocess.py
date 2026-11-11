"""Jalon 2: raw EDF -> cache (.npz par nuit) + construit data/metadata/recordings.parquet

Partie 1 : construit `recordings.parquet`, la table pivot qui décrit les 197
nuits du dataset (toute la logique vit dans src/sleep_rem/data/recordings_index.py,
déjà écrite et testée, ce script ne fait que l'appeler et sauvegarder le résultat).

Partie 2 (cette étape) : met en cache chaque nuit prétraitée dans
data/processed/<record_id>.npz, pour ne plus jamais avoir à reparser les fichiers
EDF bruts à chaque run d'entraînement.

Usage (depuis la racine du repo, avec le venv actif) :
    python scripts/preprocess.py                 # tout le dataset (197 nuits)
    python scripts/preprocess.py --limit 5        # seulement les 5 premières nuits (pour tester vite)
    python scripts/preprocess.py --force          # reconstruit le cache même si déjà présent
"""

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from tqdm import tqdm

from sleep_rem.data.edf_loader import build_record_arrays
from sleep_rem.data.recordings_index import build_recordings_index
from sleep_rem.data.splits import split_sc_by_subject, split_st_by_condition

# Force stdout en UTF-8 sur Windows, la console n'est pas toujours UTF-8 par
# défaut, ce qui ferait afficher les caractères accentués comme des symboles
# bizarres (voir scripts/01_inspect_edf_sample.py qui a la même correction)
sys.stdout.reconfigure(encoding="utf-8")

# Chemin du repo, calculé une fois, pour construire des chemins absolus peu
# importe le dossier depuis lequel ce script est lancé
REPO_ROOT = Path(__file__).resolve().parents[1]


def load_dataset_root() -> Path:
    """Lit le chemin local du dataset depuis configs/paths.local.yaml, la même
    logique que dans les scripts d'inspection des Jalons 0 et 1."""
    paths_file = REPO_ROOT / "configs" / "paths.local.yaml"
    if not paths_file.exists():
        raise FileNotFoundError(
            f"{paths_file} not found. Copy configs/paths.example.yaml to "
            "configs/paths.local.yaml and point it at your local dataset copy."
        )
    with open(paths_file, encoding="utf-8") as f:
        config = yaml.safe_load(f)
    return Path(config["dataset_root"])


def build_and_save_recordings_index() -> Path:
    """Construit l'index des 197 nuits et le sauvegarde dans
    `data/metadata/recordings.parquet`, c'est LA TABLE pivot que tout le reste du
    projet (composition.py, scripts/run_experiment.py, etc.) utilisera pour savoir
    quelles nuits appartiennent à quel groupe.

    Retourne le chemin du fichier écrit (pratique pour les tests/vérifications).
    """
    dataset_root = load_dataset_root()
    index = build_recordings_index(dataset_root)

    # Ajoute la colonne "split" (train/val/test pour SC par sujet, "test" pour
    # toutes les lignes ST), voir src/sleep_rem/data/splits.py.
    # On le fait ici, avant de sauvegarder,
    # pour que recordings.parquet contienne TOUJOURS cette
    # colonne : une seule source de vérité, pas de fichier de splits séparé à
    # garder synchronisé.
    index = split_sc_by_subject(index)
    index = split_st_by_condition(index)

    # Le format parquet ne sait stocker que des types "simples" (str, int, etc.),
    # pas des objets Python arbitraires comme pathlib.Path - on les convertit donc
    # explicitement en texte avant de sauvegarder.
    # .copy() évite de modifier l'objet `index` original par accident
    # (utile si quelqu'un réutilise cettefonction et
    # veut encore le DataFrame avec de vrais Path ensuite)
    index_to_save = index.copy()
    index_to_save["psg_path"] = index_to_save["psg_path"].astype(str)
    index_to_save["hyp_path"] = index_to_save["hyp_path"].astype(str)

    out_path = REPO_ROOT / "data" / "metadata" / "recordings.parquet"
    index_to_save.to_parquet(out_path, index=False)

    print(f"{len(index)} nuits écrites dans {out_path}")
    print(index["dataset"].value_counts().to_dict())

    return out_path


def load_recordings_index() -> pd.DataFrame:
    """Relit `recordings.parquet` depuis le disque (déjà construit par
    build_and_save_recordings_index()) et reconvertit les colonnes de chemin
    (stockées en texte dans le parquet) en vrais objets `Path`

    On relit depuis le disque plutôt que de réutiliser directement le DataFrame
    en mémoire : ça garde `recordings.parquet` comme LA source de vérité unique,
    si quelqu'un veut relancer juste la mise en cache sans reconstruire l'index
    (ou inspecter manuellement le fichier entre les deux étapes), ça marche pareil
    """
    path = REPO_ROOT / "data" / "metadata" / "recordings.parquet"
    if not path.exists():
        raise FileNotFoundError(f"{path} introuvable - lance d'abord build_and_save_recordings_index().")

    df = pd.read_parquet(path)
    df["psg_path"] = df["psg_path"].apply(Path)
    df["hyp_path"] = df["hyp_path"].apply(Path)
    return df


def cache_all_records(index: pd.DataFrame, cache_dir: Path, limit: int | None = None, force: bool = False) -> None:
    """Met en cache chaque nuit de `index` dans `cache_dir/<record_id>.npz`

    Pour chaque nuit déjà en cache (et `force=False`), on NE RAPPELLE PAS
    build_record_arrays() (ça reparserait l'EDF brut pour rien), on charge juste
    les labels déjà sauvegardés, pour quand même les compter dans le résumé final.
    Ça rend le script "reprenable": Si une exécution précédente s'est arrêtée à
    mi-chemin (ou si on relance juste pour voir le résumé), on ne refait pas le
    travail déjà fait

    `limit` : ne traiter que les N premières lignes de `index`, sert à tester
    rapidement sur quelques nuits avant de lancer les 197 au complet (qui prend
    probablement plusieurs dizaines de minutes)
    """
    cache_dir.mkdir(parents=True, exist_ok=True)
    rows = index if limit is None else index.iloc[:limit]

    # Compteurs de bon sens, séparés par sous-ensemble (SC vs ST), la fraction
    # REM devrait être du même ordre de grandeur pour les deux (~15-20%, voir
    # doc/ARCHITECTURE.md section 2), un écart énorme signalerait qu'il y a un bug
    counters = {"SC": {"n_epochs": 0, "n_rem": 0}, "ST": {"n_epochs": 0, "n_rem": 0}}
    zero_epoch_record_ids = []

    for _, row in tqdm(rows.iterrows(), total=len(rows), desc="Mise en cache"):
        out_path = cache_dir / f"{row['record_id']}.npz"

        if out_path.exists() and not force:
            labels_bin = np.load(out_path)["labels_bin"]
        else:
            record = build_record_arrays(row["psg_path"], row["hyp_path"])
            labels_bin = record["labels_bin"]
            # .astype(np.float32) : mne retourne le signal en float64 par défaut,
            # on le convertit en float32 avant de sauvegarder pour diviser par 2
            # l'espace disque utilisé (et float32 est de toute façon ce que
            # PyTorch attend en entrée des modèles, pas besoin de reconvertir plus tard)
            np.savez_compressed(
                out_path,
                signals=record["signals"].astype(np.float32),
                labels_bin=record["labels_bin"],
                stage_labels=record["stage_labels"],
                onsets_sec=record["onsets_sec"],
                sfreq=record["sfreq"],
            )

        n_epochs = len(labels_bin)
        if n_epochs == 0:
            # Signalé explicitement plutôt qu'ignoré silencieusement, voir
            # doc/ARCHITECTURE.md, ça ne devrait normalement jamais arriver
            zero_epoch_record_ids.append(row["record_id"])
        else:
            counters[row["dataset"]]["n_epochs"] += n_epochs
            counters[row["dataset"]]["n_rem"] += int(labels_bin.sum())

    print("\n=== Résumé de la mise en cache ===")
    for dataset, c in counters.items():
        if c["n_epochs"] > 0:
            rem_fraction = c["n_rem"] / c["n_epochs"]
            print(f"{dataset} : {c['n_epochs']} époques au total, fraction REM = {rem_fraction:.1%}")
    if zero_epoch_record_ids:
        print(f"ATTENTION : {len(zero_epoch_record_ids)} enregistrement(s) à 0 époque : {zero_epoch_record_ids}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--limit", type=int, default=None, help="Ne traiter que les N premières nuits (pour tester rapidement)"
    )
    parser.add_argument("--force", action="store_true", help="Reconstruit le cache même s'il existe déjà")
    args = parser.parse_args()

    # On construit le fichir d'index .parquet
    build_and_save_recordings_index()

    # On lit le fichier d'index .parquet
    index = load_recordings_index()

    cache_dir = REPO_ROOT / "data" / "processed"
    cache_all_records(index, cache_dir, limit=args.limit, force=args.force)


if __name__ == "__main__":
    main()
