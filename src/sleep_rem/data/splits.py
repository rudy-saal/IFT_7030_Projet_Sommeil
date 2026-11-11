"""Ajoute une colonne "split" à la table `recordings.parquet`, pour savoir quelles
nuits utiliser pour l'entraînement, la validation, et le test.
Voir  doc/ARCHITECTURE.md section 2 et 1 pour le contexte complet.
"""

import random

import pandas as pd

from sleep_rem.config import SEED


def _assign_subjects_to_splits(
    subject_ids: list[int], train_frac: float, val_frac: float, test_frac: float, seed: int
) -> dict[int, str]:
    """Fonction pure: Mélange une liste de numéros de sujet (seed fixe, pour que
    le split soit TOUJOURS le même d'une exécution à l'autre) et les répartit en
    3 groupes selon les fractions données.
    Retourne un dict {subject_id: "train"/"val"/"test"}.

    Pourquoi une fonction séparée plutôt que de travailler directement sur le
    DataFrame: Ça la rend testable avec une simple liste de nombres, sans avoir
    besoin du vrai dataset ni même d'un DataFrame, ce qui est utile
    pour vérifier facilement des cas limites (exemple: très peu de sujets).
    """
    if abs(train_frac + val_frac + test_frac - 1.0) > 1e-9:
        raise ValueError(f"train_frac + val_frac + test_frac doit valoir 1.0, reçu {train_frac + val_frac + test_frac}")

    # sorted() d'abord: Garantit un ordre de départ déterministe avant de
    # mélanger, sans ça l'ordre de `subject_ids` en entrée (qui peut varier
    # selon comment il a été construit) influencerait le résultat du mélange,
    # même avec la même graine
    shuffled = sorted(subject_ids)
    random.Random(seed).shuffle(shuffled)

    n = len(shuffled)
    n_train = round(n * train_frac)
    n_val = round(n * val_frac)
    # Le reste va à "test" plutôt que round(n * test_frac) séparément, cela évite que
    # les 3 comptes arrondis indépendamment ne s'additionnent pas exactement à n
    # (exemple: 0.7+0.15+0.15 de 78 sujets ne donne pas forcément 3 entiers qui
    # s'additionnent pile à 78 à cause des arrondis)
    n_test = n - n_train - n_val

    mapping: dict[int, str] = {}
    for subject_id in shuffled[:n_train]:
        mapping[subject_id] = "train"
    for subject_id in shuffled[n_train : n_train + n_val]:
        mapping[subject_id] = "val"
    for subject_id in shuffled[n_train + n_val :]:
        mapping[subject_id] = "test"

    assert len(mapping) == n  # chaque sujet assigné exactement une fois, aucun oublié
    return mapping


def split_sc_by_subject(
    recordings_df: pd.DataFrame,
    train_frac: float = 0.7,
    val_frac: float = 0.15,
    test_frac: float = 0.15,
    seed: int = SEED,
) -> pd.DataFrame:
    """Ajoute une colonne "split" ("train"/"val"/"test") aux lignes SC de
    `recordings_df`, en assignant un SUJET ENTIER (pas une nuit individuelle) à un
    seul split

    C'est le garde-fou anti-fuite de données le plus IMPORTANT de tout le Jalon 2:
    2 nuits du même sujet ne doivent JAMAIS se retrouver dans 2 splits différents,
    sinon un modèle pourrait "reconnaître" un sujet déjà vu en entraînement plutôt
    que d'apprendre à détecter le REM en général, ce qui gonflerait
    artificiellement / overfiterait les métriques de test

    Fonctionne aussi pour les 3 sujets SC qui n'ont qu'une seule nuit (13, 36, 52 -
    voir doc/ARCHITECTURE.md section 2): Ils sont traités exactement comme les
    autres sujets, juste avec une seule ligne du DataFrame à qui assigner la
    décision au lieu de deux

    Les lignes non-SC de `recordings_df` ne sont pas touchées (voir
    split_st_by_condition() pour celles-ci), on peut donc appeler les deux
    fonctions l'une après l'autre sur le même DataFrame sans qu'elles se marchent
    sur les pieds.
    """
    result = recordings_df.copy()

    sc_subject_ids = sorted(result.loc[result["dataset"] == "SC", "subject_id"].unique())
    mapping = _assign_subjects_to_splits(sc_subject_ids, train_frac, val_frac, test_frac, seed)

    is_sc = result["dataset"] == "SC"
    result.loc[is_sc, "split"] = result.loc[is_sc, "subject_id"].map(mapping)
    return result


def split_st_by_condition(recordings_df: pd.DataFrame) -> pd.DataFrame:
    """Ajoute "split"="test" à toutes les lignes ST de `recordings_df`.

    Contrairement à SC, ST n'a pas besoin d'un vrai split train/val/test : tout
    l'ensemble ST sert uniquement de jeu de test de généralisation (voir
    doc/ARCHITECTURE.md section 1), un modèle entraîné sur SC y est évalué sans
    jamais être réentraîné dessus.
    La distinction placebo/temazepam se fait déjà via la colonne "condition"
    (voir assign_st_condition() dans recordings_index.py);
    cette fonction se contente d'assigner "test" de façon
    uniforme, pour que la colonne "split" soit toujours remplie peu importe le
    sous-ensemble (SC ou ST).
    """
    result = recordings_df.copy()
    result.loc[result["dataset"] == "ST", "split"] = "test"
    return result
