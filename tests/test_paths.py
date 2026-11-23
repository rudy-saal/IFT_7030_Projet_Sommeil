"""Tests for src/sleep_rem/data/paths.py.

Tests hors ligne uniquement (tmp_path), load_dataset_root() ne fait que lire un
petit fichier YAML, pas besoin du vrai dataset pour la tester
"""

from pathlib import Path

import pytest
import yaml

from sleep_rem.data.paths import load_dataset_root


def test_load_dataset_root_reads_yaml_key(tmp_path: Path) -> None:
    """Cas normal: le fichier existe et contient la clé attendue"""
    paths_file = tmp_path / "paths.local.yaml"
    paths_file.write_text(yaml.dump({"dataset_root": str(tmp_path / "mon_dataset")}), encoding="utf-8")

    root = load_dataset_root(paths_file)

    assert root == tmp_path / "mon_dataset"


def test_load_dataset_root_raises_clear_error_if_file_missing(tmp_path: Path) -> None:
    """Un coéquipier qui n'a pas encore copié configs/paths.example.yaml vers
    configs/paths.local.yaml doit avoir un message d'erreur explicite, pas un
    FileNotFoundError générique sans contexte"""
    missing_file = tmp_path / "n_existe_pas.yaml"

    with pytest.raises(FileNotFoundError, match="paths.example.yaml"):
        load_dataset_root(missing_file)
