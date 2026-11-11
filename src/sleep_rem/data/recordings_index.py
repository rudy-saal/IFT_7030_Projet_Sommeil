"""Ce fichier construit la table pivot dans `data/metadata/recordings.parquet`,
une ligne par nuit du dataset, avec tout ce qu'on doit savoir sur elle
(sujet, SC ou ST, chemin des fichiers).
Voir doc/ARCHITECTURE.md section 2 pour le contexte complet du Jalon 2.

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


def load_sc_subject_table(dataset_root: Path) -> pd.DataFrame:
    """Lit `SC-subjects.xls`: C-à-d les métadonnées des sujets Sleep Cassette.

    Fichier `.xls` simple (une seule ligne d'en-tête, pas de piège comme pour
    ST-subjects.xls) - lecture directement validée au Jalon 0
    (scripts/00_inspect_subject_xls.py).
    Colonnes : subject, night, age, "sex (F=1)", LightsOff.
    153 lignes (78 sujets uniques, dont 3 n'ont qu'une seule nuit, voir doc/ARCHITECTURE.md section 2).

    `engine="xlrd"` est nécessaire car `.xls` est un format Excel "legacy",
    `openpyxl` (le moteur par défaut qu'utilise pandas) ne sait lire que les `.xlsx` plus
    récents.
    """
    return pd.read_excel(dataset_root / "SC-subjects.xls", engine="xlrd")


def load_st_subject_table(dataset_root: Path) -> pd.DataFrame:
    """Lit `ST-subjects.xls`: C-à-d les métadonnées des sujets Sleep Telemetry, avec
    l'information clé qu'on ne trouve nulle part ailleurs: Quelle nuit (1 ou 2)
    de chaque sujet était la nuit placebo, et laquelle était la nuit temazépam.

    Ce fichier a une particularité découverte au Jalon 0: ses 2 premières lignes
    sont des en-têtes FUSIONNÉS (un en-tête général du genre "Placebo night" qui
    chapeaute 2 sous-colonnes), pas une simple ligne d'en-tête comme SC-subjects.xls.
    `pd.read_excel(..., engine="xlrd")` seul donnerait des noms de colonnes
    inutilisables ("Unnamed: 1", etc.).
    La lecture correcte, déjà validée au Jalon 0,
    consiste à ignorer ces 2 lignes d'en-tête (`skiprows=2`) et à nommer
    nous-mêmes les colonnes (`header=None, names=[...]`).

    Retourne 22 lignes (1 par sujet), colonnes: subject, age, sex,
    placebo_night, placebo_lights_off, temazepam_night, temazepam_lights_off.
    `placebo_night`/`temazepam_night` valent 1 ou 2 (numéro de nuit) et sont
    toujours complémentaires (placebo_night + temazepam_night == 3),
    déjà vérifié au Jalon 0.
    """
    return pd.read_excel(
        dataset_root / "ST-subjects.xls",
        engine="xlrd",
        header=None,
        skiprows=2,
        names=["subject", "age", "sex", "placebo_night", "placebo_lights_off", "temazepam_night", "temazepam_lights_off"],
    )


def assign_st_condition(st_records_df: pd.DataFrame, st_subjects_df: pd.DataFrame) -> pd.DataFrame:
    """Ajoute une colonne "condition" ("placebo" ou "temazepam") aux nuits ST, en
    utilisant ST-subjects.xls afin de savoir quelle nuit (1 ou 2) était laquelle.

    (READ!!!) C'est LE point le plus important à bien faire pour tout le projet:
    L'objectif de généralisation (doc/ARCHITECTURE.md section 1) dépend d'évaluer
    séparément sur les nuits placebo et temazépam, donc une erreur ici fausserait
    silencieusement TOUTE cette comparaison.

    On fait une jointure sur `subject_id`, puis on détermine la condition de
    chaque nuit en comparant son numéro de nuit (`night`) à `placebo_night` et
    `temazepam_night` de son sujet.
    On vérifie ensuite, avec des `assert` explicites plutôt que de faire confiance aveuglément à la jointure, que :
      - CHAQUE nuit a bien trouvé un sujet correspondant (pas de `NaN` après la
        jointure, un sujet dans les fichiers EDF mais absent du `.xls` serait
        un signe de problème sérieux avec le dataset);
      - CHAQUE nuit a bien reçu une condition (donc son `night` correspondait à
        `placebo_night` OU `temazepam_night`, pas ni l'un ni l'autre);
      - On a EXACTEMENT 22 sujets, chacun avec exactement 1 nuit placebo et 1
        nuit temazépam (jamais les deux nuits avec la même condition).

    Retourne `st_records_df` avec une colonne `condition` en plus, les autres
    colonnes (record_id, subject_id, night, psg_path, hyp_path) restent inchangées.
    """
    # On ne garde que les colonnes dont on a besoin de st_subjects_df pour la
    # jointure, renommé "subject" -> "subject_id" pour matcher le nom de colonne
    # utilisé côté st_records_df (évite d'avoir 2 colonnes quasi-identiques
    # "subject" et "subject_id" après la fusion).
    subjects_slim = st_subjects_df[["subject", "placebo_night", "temazepam_night"]].rename(
        columns={"subject": "subject_id"}
    )

    merged = st_records_df.merge(subjects_slim, on="subject_id", how="left")

    if merged["placebo_night"].isnull().any():
        missing_subjects = sorted(merged.loc[merged["placebo_night"].isnull(), "subject_id"].unique().tolist())
        raise ValueError(
            f"Sujet(s) {missing_subjects} présent(s) dans les fichiers EDF mais absent(s) de ST-subjects.xls."
        )

    # np.where(condition, valeur_si_vrai, valeur_si_faux):
    # Pour chaque ligne, oncompare son "night" à "placebo_night" du même sujet,
    # si ça correspond,condition="placebo",
    # sinon on suppose "temazepam" (vérifié juste après)
    merged["condition"] = merged["night"].eq(merged["placebo_night"]).map({True: "placebo", False: "temazepam"})

    # Vérification que l'hypothèse "sinon c'est forcément temazepam" était bien
    # fondée: Les nuits qu'on vient de marquer "temazepam" doivent VRAIMENT
    # correspondre à temazepam_night, pas être une nuit qui ne correspond à rien du tout.
    is_temazepam = merged["condition"] == "temazepam"
    if not merged.loc[is_temazepam, "night"].eq(merged.loc[is_temazepam, "temazepam_night"]).all():
        raise ValueError(
            "Au moins une nuit ST a un numéro de nuit qui ne correspond ni à "
            "placebo_night ni à temazepam_night pour son sujet - incohérence dans ST-subjects.xls."
        )

    result = merged.drop(columns=["placebo_night", "temazepam_night"])

    # Garde-fou final : exactement 22 sujets, chacun avec exactement 1 nuit de
    # chaque condition (pas 2 nuits placebo par erreur, par exemple).
    condition_sets_per_subject = result.groupby("subject_id")["condition"].apply(lambda s: set(s.tolist()))
    if not (condition_sets_per_subject == {"placebo", "temazepam"}).all():
        bad_subjects = condition_sets_per_subject[condition_sets_per_subject != {"placebo", "temazepam"}]
        raise ValueError(f"Sujet(s) sans exactement 1 nuit placebo + 1 nuit temazepam : {bad_subjects.to_dict()}")

    return result


# Ordre de colonnes fixe pour la table finale à traiter, avoir un ordre prévisible facilite
# la lecture (exemple: print(df.head())) et évite toute dépendance accidentelle à
# l'ordre dans lequel pandas a assemblé les colonnes en interne.
RECORDINGS_INDEX_COLUMNS = ["record_id", "dataset", "subject_id", "night", "condition", "psg_path", "hyp_path"]


def build_recordings_index(dataset_root: Path) -> pd.DataFrame:
    """Compose tout ce qui précède: Construit la table complète des 197 nuits du
    dataset (153 SC + 44 ST), c'est la fonction que `scripts/preprocess.py`
    va appeller pour produire `data/metadata/recordings.parquet`

    Pour les nuits SC, la colonne "condition" est `None`, il n'y a pas de notion
    de condition médicamenteuse pour ce sous-ensemble (sujets sains, sans
    intervention).
    Seules les nuits ST ont une vraie valeur ("placebo" ou
    "temazepam"), via assign_st_condition() (voire étape précédente).
    """
    sc_records = discover_sc_records(dataset_root)
    sc_records["condition"] = None

    st_records = discover_st_records(dataset_root)
    st_subjects = load_st_subject_table(dataset_root)
    st_records = assign_st_condition(st_records, st_subjects)

    # pd.concat empile les deux DataFrames l'un sous l'autre (SC puis ST).
    # ignore_index=True réindexe de 0 à 196 plutôt que de garder les index
    # d'origine de chaque morceau (qui se chevaucheraient sinon, ex. deux lignes
    # d'index 0, une pour SC et une pour ST).
    index = pd.concat([sc_records, st_records], ignore_index=True)

    return index[RECORDINGS_INDEX_COLUMNS]
