"""Résolution de `dataset_root`, le chemin local (différent sur chaque machine de
l'équipe) vers le dataset Sleep-EDF Expanded extrait, lu depuis
`configs/paths.local.yaml` (gitignored, voir `configs/paths.example.yaml` pour le
modèle à copier)

Utilisé à 2 endroits qui ont chacun besoin de ce chemin pour une raison différente:
  - `scripts/preprocess.py`, pour retrouver les fichiers EDF bruts à mettre en cache.
  - `src/sleep_rem/data/composition.py::load_recordings_index()`, pour reconstruire des
    chemins absolus à partir des chemins RELATIFS stockés dans `recordings.parquet`
    (voir ce fichier: on ne stocke plus de chemins absolus depuis la review de code
    de Mathieu du 2026-11-19, un chemin absolu propre à la machine de Louis n'aurait
    aucun sens une fois le fichier `git pull`é par Mathieu ou Rudy).

Centralisé ici plutôt que dupliqué dans ces 2 endroits (c'était le cas avant cette
correction: `scripts/preprocess.py` avait sa propre fonction `load_dataset_root()`
quasi identique à celle-ci).
"""

from pathlib import Path

import yaml

# src/sleep_rem/data/paths.py -> data/ -> sleep_rem/ -> src/ -> racine du repo
REPO_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_PATHS_FILE = REPO_ROOT / "configs" / "paths.local.yaml"


def load_dataset_root(paths_file: Path = DEFAULT_PATHS_FILE) -> Path:
    """Lit la clé `dataset_root` de `configs/paths.local.yaml` et la retourne comme
    `Path`.

    `paths_file` est un paramètre optionnel surtout pour les tests (pointer vers un
    faux fichier YAML dans `tmp_path`), en usage normal on laisse la valeur par
    défaut (`DEFAULT_PATHS_FILE`).

    Lève une erreur explicite plutôt qu'un `FileNotFoundError`/`KeyError` obscur si ce
    fichier (propre à chaque machine, jamais commité) n'a pas encore été créé
    """
    if not paths_file.exists():
        raise FileNotFoundError(
            f"{paths_file} introuvable. Copier configs/paths.example.yaml vers "
            "configs/paths.local.yaml et y indiquer le chemin local vers le dataset."
        )
    with open(paths_file, encoding="utf-8") as f:
        config = yaml.safe_load(f)
    return Path(config["dataset_root"])
