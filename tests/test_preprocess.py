"""Tests for scripts/preprocess.py (partie 1 : construction de recordings.parquet).

Ce test appelle la VRAIE fonction qui écrit dans data/metadata/recordings.parquet
(le fichier réel du projet, pas un fichier temporaire), c'est voulu: c'est
exactement ce que fait le script en production, et réécrire ce fichier à chaque
exécution du test est sans danger (le résultat est déterministe, calculé à partir
du dataset qui ne change pas).
"""

import sys
from pathlib import Path

import pandas as pd

# scripts/ n'est pas un package Python importable normalement (pas de __init__.py,
# ce sont des outils en ligne de commande autonomes), on ajoute son dossier au
# chemin de recherche de Python juste pour ce test, afin de pouvoir appeler
# directement sa fonction plutôt que de lancer un sous-processus
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from preprocess import build_and_save_recordings_index  # noqa: E402


def test_build_and_save_recordings_index_round_trips(dataset_root: Path) -> None:
    """Construit et sauvegarde recordings.parquet, puis le relit depuis le disque
    pour vérifier que ce qui a été écrit est bien ce qu'on voulait écrire, un
    format comme parquet peut en théorie changer des types de données en route
    (ex. int -> float), ce test l'attraperait."""
    out_path = build_and_save_recordings_index()

    assert out_path.exists()

    reloaded = pd.read_parquet(out_path)
    assert len(reloaded) == 197
    assert list(reloaded.columns) == ["record_id", "dataset", "subject_id", "night", "condition", "psg_path", "hyp_path"]
    assert reloaded["dataset"].value_counts().to_dict() == {"SC": 153, "ST": 44}
    assert reloaded["condition"].isnull().sum() == 153  # Toutes les nuits SC
    assert reloaded["condition"].notnull().sum() == 44  # Toutes les nuits ST
