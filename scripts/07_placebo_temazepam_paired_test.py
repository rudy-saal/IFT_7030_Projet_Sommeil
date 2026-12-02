"""Test statistique APPARIÉ placebo vs temazépam (dans ST).
Les 22 sujets ST ont chacun une nuit placebo ET une nuit
temazépam (voir notre présentation/rapport), ce qui en fait donc un vrai design
apparié, et non 2 échantillons indépendants. Donc un test de comparaison de
moyennes classique (t-test non-apparié) serait méthodologiquement faux ici.

Pour chaque modèle déjà entraîné (ou on a un checkpoint existant dans results/runs/, on ne faitPAS
de réentraînement, on fait uniquement de l'inférence sur des poids déjà prêts):
  1. Prédit sur ST-placebo et ST-temazépam séparément.
  2. Regroupe les époques PAR SUJET (pas juste par nuit) via le fichier recordings.parquet
  3. Calcule le macro-F1 PAR SUJET dans chaque condition (22 valeurs par
     condition)
  4. Apparie les 22 paires (même sujet, 2 conditions) et applique:
     - Un test Wilcoxon signed-rank (test principal, non-paramétrique, nous jugeons cela approprié
       pour un N=22 et une métrique dont on ne peut pas garantir la normalité)
       Lien pour en savoir plus: https://en.wikipedia.org/wiki/Wilcoxon_signed-rank_test
     - t-test apparié (référence/comparaison, voir la note de limite plus bas).

Une limite méthodologique que nous mentionnerons aussi dans le rapport: Le macro-F1 par sujet est
calculé sur UNE SEULE nuit par condition (~800-1000 époques), donc plus
"bruité" qu'un macro-F1 agrégé sur tout ST, c'est attendu et acceptable ici,
puisqu'on teste justement "est-ce que LE MÊME sujet change de score selon la
condition", pas le taux réel au niveau époque

Produit `results/placebo_temazepam_paired_test.csv` (une ligne par modèle x config de canaux).

Usage (depuis la racine du projet, avec le venv actif) :
    python scripts/07_placebo_temazepam_paired_test.py
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from scipy import stats
from torch.utils.data import DataLoader

sys.stdout.reconfigure(encoding="utf-8")

sys.path.insert(0, str(Path(__file__).resolve().parent))
import run_experiment  # noqa: E402

from sleep_rem.data.composition import SleepEpochsDataset, get_split_arrays, load_recordings_index  # noqa: E402
from sleep_rem.evaluation.metrics import compute_metrics  # noqa: E402

REPO_ROOT = Path(__file__).resolve().parents[1]
OUT_PATH = REPO_ROOT / "results" / "placebo_temazepam_paired_test.csv"

MODEL_ORDER = ["classical_lr", "classical_rf", "xgboost", "cnn1d", "attnsleep"]
CHANNEL_ORDER = ["eeg_only", "eog_only", "eeg_eog"]


def predict_with_record_ids(estimator, family: str, channels: str, eval_on: str, device: str) -> dict:
    """Même logique de prédiction que run_experiment.py::evaluate(), mais retourne
    aussi `record_id_per_epoch` (nécessaire pour regrouper par sujet ensuite),
    evaluate() ne retourne que les métriques déjà agrégées, et pas les prédictions
    brutes.
    Dupliqué volontairement ici plutôt que de modifier evaluate() (fichier partagé déjà revu par l'équipe) pour ce besoin d'analyse ponctuel
    """
    arrays = get_split_arrays(eval_on, "test", channels)

    if family == "torch":
        dataset = SleepEpochsDataset(arrays["signals"], arrays["labels"])
        loader = DataLoader(dataset, batch_size=128, shuffle=False)
        y_true, y_pred = run_experiment.predict_torch_on_loader(estimator, loader, device)
    elif family == "classical":
        from sleep_rem.features.classical_features import build_feature_matrix

        X_eval = build_feature_matrix(arrays["signals"])
        y_true = arrays["labels"]
        y_pred = estimator.predict(X_eval)
    else:
        raise ValueError(f"family inconnue : '{family}'")

    return {"y_true": y_true, "y_pred": y_pred, "record_id_per_epoch": arrays["record_id_per_epoch"]}


def per_subject_macro_f1(y_true: np.ndarray, y_pred: np.ndarray, record_id_per_epoch: np.ndarray, record_id_to_subject: dict) -> pd.Series:
    """Calcule le macro-F1 séparément pour chaque sujet (pas chaque nuit, un
    sujet ST n'a qu'une seule nuit par condition, donc "par sujet" et "par
    nuit" coincident ICI, mais on regroupe explicitement par subject_id plutôt
    que par record_id pour que le code reste correct même si un sujet avait un
    jour plusieurs nuits dans la même condition (dans un autre dataset par exemple))"""
    subject_per_epoch = np.array([record_id_to_subject[r] for r in record_id_per_epoch])
    rows = []
    for subject_id in sorted(set(subject_per_epoch)):
        mask = subject_per_epoch == subject_id
        metrics = compute_metrics(y_true[mask], y_pred[mask])
        rows.append({"subject_id": subject_id, "macro_f1": metrics["macro_f1"]})
    return pd.DataFrame(rows).set_index("subject_id")["macro_f1"]


def run_paired_test(model_name: str, channels: str, device: str, record_id_to_subject: dict) -> dict:
    estimator, family, _ = run_experiment.train_or_load_model(model_name, channels, "sc", device=device, force=False)

    placebo = predict_with_record_ids(estimator, family, channels, "st_placebo", device)
    temazepam = predict_with_record_ids(estimator, family, channels, "st_temazepam", device)

    placebo_scores = per_subject_macro_f1(placebo["y_true"], placebo["y_pred"], placebo["record_id_per_epoch"], record_id_to_subject)
    temazepam_scores = per_subject_macro_f1(temazepam["y_true"], temazepam["y_pred"], temazepam["record_id_per_epoch"], record_id_to_subject)

    # Alignement explicite par subject_id (pas juste par position), c'est juste un garde-fou
    # au cas où un sujet manquerait d'un côté (ne devrait jamais arriver, voir
    # assign_st_condition(), mais on préfère planter clairement que de mal aligner)
    paired = pd.concat([placebo_scores.rename("placebo"), temazepam_scores.rename("temazepam")], axis=1, join="inner")
    if len(paired) != 22:
        raise RuntimeError(f"{model_name}/{channels} : {len(paired)} sujets appariés trouvés, 22 attendus.")

    wilcoxon_stat, wilcoxon_p = stats.wilcoxon(paired["placebo"], paired["temazepam"])
    ttest_stat, ttest_p = stats.ttest_rel(paired["placebo"], paired["temazepam"])

    return {
        "model": model_name,
        "channels": channels,
        "n_subjects": len(paired),
        "mean_macro_f1_placebo": paired["placebo"].mean(),
        "mean_macro_f1_temazepam": paired["temazepam"].mean(),
        "mean_diff_temazepam_minus_placebo": (paired["temazepam"] - paired["placebo"]).mean(),
        "wilcoxon_statistic": wilcoxon_stat,
        "wilcoxon_pvalue": wilcoxon_p,
        "ttest_statistic": ttest_stat,
        "ttest_pvalue": ttest_p,
    }


def main() -> None:
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Device : {device}")

    recordings = load_recordings_index()
    record_id_to_subject = dict(zip(recordings["record_id"], recordings["subject_id"]))

    results = []
    for model_name in MODEL_ORDER:
        for channels in CHANNEL_ORDER:
            print(f"\n=== {model_name} / {channels} ===")
            row = run_paired_test(model_name, channels, device, record_id_to_subject)
            print(
                f"  placebo={row['mean_macro_f1_placebo']:.3f}  temazepam={row['mean_macro_f1_temazepam']:.3f}  "
                f"Wilcoxon p={row['wilcoxon_pvalue']:.4f}  t-test p={row['ttest_pvalue']:.4f}"
            )
            results.append(row)

    table = pd.DataFrame(results).sort_values(by=["model", "channels"], ignore_index=True)
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(OUT_PATH, index=False)
    print(f"\nRésultats écrits dans {OUT_PATH}")

    significant = table[table["wilcoxon_pvalue"] < 0.05]
    print(f"\n{len(significant)}/{len(table)} combinaisons avec une différence significative (Wilcoxon, p<0.05) :")
    if len(significant):
        print(significant[["model", "channels", "mean_diff_temazepam_minus_placebo", "wilcoxon_pvalue"]].to_string(index=False))


if __name__ == "__main__":
    main()
