"""Jalon 2: raw EDF -> cache (.npz par nuit) + construit data/metadata/recordings.parquet

Partie 1 : construit `recordings.parquet`, la table pivot qui décrit les 197
nuits du dataset (toute la logique vit dans src/sleep_rem/data/recordings_index.py,
déjà écrite et testée, ce script ne fait que l'appeler et sauvegarder le résultat).

Partie 2: Met en cache chaque nuit prétraitée dans data/processed/<record_id>.npz,
pour ne plus jamais avoir à reparser les fichiers EDF bruts à chaque run
d'entraînement

Partie 3 (ajoutée le 2026-11-19, suite au point 1 de la review de Mathieu): Calcule
les statistiques de normalisation par canal (moyenne/écart-type, sur SC-train
uniquement) et les sauvegarde dans data/metadata/channel_stats.json, voir
src/sleep_rem/data/normalization.py et composition.py pour comment elles sont
réutilisées ensuite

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
from tqdm import tqdm

from sleep_rem.data.composition import load_epochs_for_records, load_recordings_index
from sleep_rem.data.edf_loader import build_record_arrays
from sleep_rem.data.normalization import compute_channel_stats, save_channel_stats
from sleep_rem.data.paths import load_dataset_root
from sleep_rem.data.recordings_index import build_recordings_index
from sleep_rem.data.splits import split_sc_by_subject, split_st_by_condition

# Force stdout en UTF-8 sur Windows, la console n'est pas toujours UTF-8 par
# défaut, ce qui ferait afficher les caractères accentués comme des symboles
# bizarres (voir scripts/01_inspect_edf_sample.py qui a la même correction)
sys.stdout.reconfigure(encoding="utf-8")

# Chemin du repo, calculé une fois, pour construire des chemins absolus peu
# importe le dossier depuis lequel ce script est lancé
REPO_ROOT = Path(__file__).resolve().parents[1]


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
    # pas des objets Python arbitraires comme pathlib.Path, on les convertit donc
    # explicitement en texte avant de sauvegarder.
    # .copy() évite de modifier l'objet `index` original par accident
    # (utile si quelqu'un réutilise cettefonction et
    # veut encore le DataFrame avec de vrais Path ensuite)
    #
    # Important (correction du 2026-11-19, suite à la review de Mathieu): On
    # convertit les chemins en RELATIFS à dataset_root avant de les transformer en
    # texte, pas en chemins absolus comme avant. recordings.parquet est versionné
    # dans git (contrairement à dataset_root lui-même), un chemin absolu y aurait
    # gravé le chemin Windows local de la personne qui a lancé ce script (ex. celui
    # de Louis), ce qui aurait planté chez Mathieu/Rudy après un `git pull`.
    # .relative_to(dataset_root) fonctionne ici car build_recordings_index() a
    # construit tous ces chemins À PARTIR de dataset_root (via .glob()), donc
    # chaque psg_path/hyp_path est garanti être un sous-chemin de dataset_root
    index_to_save = index.copy()
    index_to_save["psg_path"] = index_to_save["psg_path"].apply(lambda p: p.relative_to(dataset_root)).astype(str)
    index_to_save["hyp_path"] = index_to_save["hyp_path"].apply(lambda p: p.relative_to(dataset_root)).astype(str)

    out_path = REPO_ROOT / "data" / "metadata" / "recordings.parquet"
    index_to_save.to_parquet(out_path, index=False)

    print(f"{len(index)} nuits écrites dans {out_path}")
    print(index["dataset"].value_counts().to_dict())

    return out_path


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


def compute_and_save_channel_stats(index: pd.DataFrame, cache_dir: Path, out_path: Path) -> None:
    """Calcule les statistiques de normalisation (moyenne/écart-type par canal,
    voir src/sleep_rem/data/normalization.py) sur **SC-train uniquement**, et les
    sauvegarde dans `out_path` (data/metadata/channel_stats.json en usage normal)

    Doit être appelée APRÈS cache_all_records() (a besoin des .npz déjà écrits sur
    disque pour toutes les nuits SC-train). `channel_config="eeg_eog"` donne ici
    les 3 canaux complets (pas un sous-ensemble), on calcule toujours les stats
    des 3 canaux en une fois, le découpage à une configuration de canaux donnée se
    fait séparément, à la lecture (voir composition.py::load_epochs_for_records)

    `normalize=False` : on a besoin ici des signaux BRUTS de SC-train pour calculer
    ces statistique,les calculer sur des signaux déjà normalisés n'aurait aucun
    sens (et de toute façon, le fichier de statistiques qu'on est en train de
    construire n'existe pas encore à ce moment précis)
    """
    sc_train_ids = index.loc[(index["dataset"] == "SC") & (index["split"] == "train"), "record_id"].tolist()
    arrays = load_epochs_for_records(sc_train_ids, channel_config="eeg_eog", cache_dir=cache_dir, normalize=False)

    stats = compute_channel_stats(arrays["signals"])
    save_channel_stats(stats, out_path)

    print(f"\nStatistiques de normalisation (SC-train, {len(sc_train_ids)} nuits) écrites dans {out_path}")
    print(stats)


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

    # Les statistiques de normalisation ont besoin du cache COMPLET de SC-train
    # avec --limit, rien ne garantit que toutes les nuits SC-train sont cachées
    # (seulement les N premières lignes de l'index), donc on skip cette étape
    # plutôt que de planter sur un .npz manquant
    if args.limit is None:
        stats_path = REPO_ROOT / "data" / "metadata" / "channel_stats.json"
        compute_and_save_channel_stats(index, cache_dir, stats_path)
    else:
        print("\n--limit utilisé : statistiques de normalisation NON recalculées (besoin du cache complet de SC-train).")


if __name__ == "__main__":
    main()
