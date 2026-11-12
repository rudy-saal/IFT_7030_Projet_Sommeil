"""Métriques d'évaluation, communes aux 3 pistes de modèles (classique/XGBoost,
CNN1D, AttnSleep), voir doc/ARCHITECTURE.md section 6.

Pourquoi pas juste la métrique d'accuracy: La tâche est déséquilibrée (REM ≈ 13-20% des
époques selon le sous-ensemble, voir le Jalon 2), un modèle qui prédit toujours
"non-REM" aurait déjà ~85% d'accuracy sans jamais détecter le moindre REM. Les
métriques ci-dessous (surtout macro-F1 et le rappel REM) ne se laissent pas
tromper par ce genre de modèle paresseux.
"""

import numpy as np
from sklearn.metrics import cohen_kappa_score, confusion_matrix, f1_score, precision_recall_fscore_support

# Dans notre encodage binaire (voir STAGE_TO_BINARY dans config.py), 1 = REM.
REM_LABEL = 1


def compute_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    """Calcule toutes les métriques qu'on rapporte pour une évaluation: macro-F1
    (métrique principale), précision/rappel/F1 spécifiquement pour la classe REM,
    kappa de Cohen, accuracy, et la matrice de confusion.

    `y_true`/`y_pred`: tableaux 1D de 0 (non-REM) et 1 (REM), même longueur.

    Retourne un dict avec des types Python "simples" (float, list imbriquée pour
    la matrice de confusion) plutôt que des types numpy, ça le rend directement
    sérialisable en JSON (utile pour results/comparison_table.csv au Jalon 4),
    pas besoin de convertir plus tard.
    """
    # average="macro" : calcule le F1 séparément pour chaque classe (REM et
    # non-REM), puis fait la moyenne SANS pondérer par la taille des classes -
    # contrairement à average="weighted", une classe minoritaire (REM) compte
    # donc autant que la classe majoritaire dans le score final.
    macro_f1 = f1_score(y_true, y_pred, average="macro", zero_division=0)

    # precision_recall_fscore_support retourne un tableau PAR CLASSE (ici [0, 1]) -
    # labels=[REM_LABEL] force à ne calculer que pour la classe REM, pour ne pas
    # avoir à extraire manuellement l'indice correspondant après coup.
    rem_precision, rem_recall, rem_f1, _ = precision_recall_fscore_support(
        y_true, y_pred, labels=[REM_LABEL], average=None, zero_division=0
    )

    kappa = cohen_kappa_score(y_true, y_pred)
    accuracy = float(np.mean(np.asarray(y_true) == np.asarray(y_pred)))

    # .tolist() : convertit le tableau numpy 2D de la matrice de confusion en
    # liste de listes Python, voir la note sur la sérialisation JSON ci-dessus.
    conf_matrix = confusion_matrix(y_true, y_pred, labels=[0, 1]).tolist()

    return {
        "macro_f1": float(macro_f1),
        "rem_precision": float(rem_precision[0]),
        "rem_recall": float(rem_recall[0]),
        "rem_f1": float(rem_f1[0]),
        "kappa": float(kappa),
        "accuracy": accuracy,
        "confusion_matrix": conf_matrix,
    }


def majority_class_floor(y_true: np.ndarray) -> dict:
    """Calcule les mêmes métriques que compute_metrics(), mais pour un modèle
    "paresseux" qui prédit TOUJOURS la classe majoritaire (peu importe le signal
    d'entrée), le plancher minimum que tout modèle réel doit battre.

    Pourquoi c'est un garde-fou utile : avec ~85% de non-REM, un modèle buggé qui
    prédit toujours 0 aurait une bonne accuracy mais un rappel REM de 0% et un
    kappa proche de 0, exactement les symptômes à surveiller. Comparer le
    macro-F1 d'un vrai modèle à CE plancher (pas juste à "l'accuracy semble
    bonne") est le test de bon sens qu'on applique à chaque piste du Jalon 3.
    """
    y_true = np.asarray(y_true)
    # np.bincount compte les occurrences de 0 et de 1 ; argmax donne la classe la
    # plus fréquente (0 si non-REM est majoritaire, ce qui est toujours notre cas).
    majority_label = int(np.bincount(y_true).argmax())
    y_pred_majority = np.full_like(y_true, fill_value=majority_label)

    return compute_metrics(y_true, y_pred_majority)
