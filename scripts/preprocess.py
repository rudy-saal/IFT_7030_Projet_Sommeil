"""Jalon 2: raw EDF -> cache (.npz par nuit) + construit data/metadata/recordings.parquet

Partie 1 (cette étape) : construit `recordings.parquet`, la table pivot qui décrit
les 197 nuits du dataset (toute la logique vit dans
src/sleep_rem/data/recordings_index.py, déjà écrite et testée, ce script ne fait
que l'appeler et sauvegarder le résultat).

Partie 2 (TODO, prochaine étape) : met en cache chaque nuit prétraitée dans
data/processed/<record_id>.npz.

Usage (depuis la racine du repo, avec le venv actif) :
    python scripts/preprocess.py
"""

import sys
from pathlib import Path

import yaml

from sleep_rem.data.recordings_index import build_recordings_index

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


if __name__ == "__main__":
    build_and_save_recordings_index()
