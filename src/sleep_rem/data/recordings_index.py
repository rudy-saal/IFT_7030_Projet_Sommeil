"""Ce fichier construit la table pivot dans `data/metadata/recordings.parquet`,
une ligne par nuit du dataset, avec tout ce qu'on doit savoir sur elle
(sujet, SC ou ST, chemin des fichiers).
Voir doc/ARCHITECTURE.md section 2 pour le contexte complet du Jalon 2.

TODO (reste à écrire, Jalon 2):
- load_sc_subject_table / load_st_subject_table : extrait en fonctions réutilisables
  la lecture des .xls déjà validée au Jalon 0 (scripts/00_inspect_subject_xls.py).
- assign_st_condition : jointure (subject_id, night) -> placebo/temazepam.
- build_recordings_index : compose tout, retourne la table complète des 197 nuits.
"""

from pathlib import Path

import pandas as pd

from sleep_rem.data.edf_loader import find_hypnogram_path


def _parse_subject_night(record_id: str) -> tuple[int, int]:
    """Extrait le numéro de sujet et de nuit à partir du "code" à 8 caractères qui
    préfixe chaque fichier (exemple: "SC4001E0" ou "ST7011J0").

    Les deux études (SC et ST) suivent la MÊME structure de positions, seul le
    préfixe de 3 lettres change :
        SC4001E0  ->  "SC4"(étude) + "00"(sujet) + "1"(nuit) + "E"(lettre fixe) + "0"
        ST7011J0  ->  "ST7"(étude) + "01"(sujet) + "1"(nuit) + "J"(lettre fixe) + "0"

    Donc peu importe SC ou ST: Les caractères 3 et 4 (indices 3:5) sont toujours le
    numéro de sujet (2 chiffres), et le caractère 5 est toujours le numéro de nuit.
    On vérifie ça une seule fois ici plutôt que de dupliquer cette logique dans
    discover_sc_records ET discover_st_records
    """
    subject_id = int(record_id[3:5])
    night = int(record_id[5])
    return subject_id, night


def _discover_records(subset_dir: Path, dataset_label: str) -> pd.DataFrame:
    """Logique commune à discover_sc_records() et discover_st_records(): Parcourt
    un dossier (sleep-cassette/ ou sleep-telemetry/), trouve chaque PSG, son
    Hypnogram associé (via find_hypnogram_path, déjà écrit et testé lors du Jalon 1), et
    construit une ligne de métadonnées par nuit

    `dataset_label` ("SC" ou "ST") est juste stocké tel quel dans la colonne
    "dataset" du résultat, cette fonction ne sait pas elle-même dans quel sous-
    dossier elle est appelée, c'est `subset_dir` qui le détermine.
    """
    rows = []
    for psg_path in sorted(subset_dir.glob("*-PSG.edf")):
        hyp_path = find_hypnogram_path(psg_path)  # Lève une erreur claire si ambigu/absent
        record_id = psg_path.stem[:7]  # Exemple: "SC4001E" - identifiant stable, voir find_hypnogram_path
        subject_id, night = _parse_subject_night(psg_path.stem)
        rows.append(
            {
                "record_id": record_id,
                "dataset": dataset_label,
                "subject_id": subject_id,
                "night": night,
                "psg_path": psg_path,
                "hyp_path": hyp_path,
            }
        )
    return pd.DataFrame(rows)


def discover_sc_records(dataset_root: Path) -> pd.DataFrame:
    """Trouve les 153 nuits de Sleep Cassette (sujets sains, sans médicament)

    Retourne un DataFrame avec une ligne par nuit: record_id, dataset="SC",
    subject_id, night, psg_path, hyp_path.
    """
    return _discover_records(dataset_root / "sleep-cassette", "SC")


def discover_st_records(dataset_root: Path) -> pd.DataFrame:
    """Trouve les 44 nuits de Sleep Telemetry (étude avec placebo/temazépam)

    Même format que discover_sc_records(), la colonne "condition"
    (placebo/temazepam) n'est PAS encore ajoutée ici, ce sera le travail
    d'assign_st_condition() (prochaine étape), puisqu'elle a besoin de lire
    ST-subjects.xls en plus de cette liste de fichiers.
    """
    return _discover_records(dataset_root / "sleep-telemetry", "ST")
