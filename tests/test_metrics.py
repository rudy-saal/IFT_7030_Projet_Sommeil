"""Tests for src/sleep_rem/evaluation/metrics.py.

Tout ici est hors ligne (pas besoin du dataset), metrics.py n'a aucune
dépendance au reste du projet, c'est le fichier le plus simple à tester."""

import numpy as np
from sklearn.metrics import cohen_kappa_score, f1_score

from sleep_rem.evaluation.metrics import compute_metrics, majority_class_floor


def test_compute_metrics_matches_hand_computed_example() -> None:
    """5 exemples choisis à la main : 2 vrais positifs, 1 vrai négatif, 1 faux
    positif, 1 faux négatif, on recalcule macro-F1/kappa via sklearn directement
    (pas "à la main" au sens littéral, mais indépendamment de compute_metrics)
    pour confirmer qu'on ne s'est pas trompé dans les arguments passés à sklearn."""
    y_true = np.array([0, 0, 0, 1, 1])
    y_pred = np.array([0, 0, 1, 1, 0])

    result = compute_metrics(y_true, y_pred)

    assert result["macro_f1"] == f1_score(y_true, y_pred, average="macro")
    assert result["kappa"] == cohen_kappa_score(y_true, y_pred)
    assert result["accuracy"] == 0.6  # 3 corrects sur 5
    # Classe REM (1) : 2 vrais REM au total, 1 correctement prédit (indice 3),
    # 1 raté (indice 4) ; 1 faux REM prédit (indice 2).
    assert result["rem_recall"] == 0.5  # 1/2 REM retrouvés
    assert result["rem_precision"] == 0.5  # 1/2 prédictions REM étaient correctes
    assert result["confusion_matrix"] == [[2, 1], [1, 1]]  # [[TN, FP], [FN, TP]]


def test_compute_metrics_returns_json_friendly_types() -> None:
    """results/comparison_table.csv (Jalon 4) aura besoin de sérialiser ce dict -
    pas de types numpy qui planteraient un json.dumps()."""
    result = compute_metrics(np.array([0, 1, 0, 1]), np.array([0, 1, 1, 0]))

    for key in ("macro_f1", "rem_precision", "rem_recall", "rem_f1", "kappa", "accuracy"):
        assert isinstance(result[key], float)
    assert isinstance(result["confusion_matrix"], list)
    assert isinstance(result["confusion_matrix"][0], list)


def test_majority_class_floor_is_a_weak_baseline() -> None:
    """Sur un déséquilibre réaliste (80% non-REM), le prédicteur majoritaire ne
    détecte JAMAIS le REM, rappel REM à 0% et kappa proche de 0. C'est
    exactement le plancher que les vrais modèles doivent battre nettement."""
    rng = np.random.default_rng(seed=42)
    y_true = rng.choice([0, 1], size=1000, p=[0.8, 0.2])

    floor = majority_class_floor(y_true)

    assert floor["rem_recall"] == 0.0  # ne prédit jamais REM
    assert abs(floor["kappa"]) < 0.01  # aucun accord au-delà du hasard
    assert floor["accuracy"] > 0.7  # mais l'accuracy a l'air "bonne", piège classique


def test_majority_class_floor_picks_the_actual_majority_label() -> None:
    """Vérifie explicitement que le plancher prédit bien la classe la PLUS
    fréquente, pas toujours 0 par accident de code."""
    # Ici REM (1) est artificiellement la classe majoritaire.
    y_true = np.array([1, 1, 1, 0])

    floor = majority_class_floor(y_true)

    assert floor["accuracy"] == 0.75  # prédit "1" partout, correct 3/4 fois
