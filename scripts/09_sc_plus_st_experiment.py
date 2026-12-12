"""
Une question nous est parvenue: Est-ce qu'entraîner sur SC+ST (plutôt que SC seul) aide ou
nuit, par rapport à notre protocole officiel qui garde ST réservé seulement à
l'évaluation de généralisation ?

Contexte important (voir `configs/data/sc_plus_st.yaml` et `doc/ARCHITECTURE.md`
section 2): c
Ce fichier de configuration existe depuis le Jalon 3 (version présentée lors des présentations) mais n'a **jamais été utilisé**,
et pour cause, tel quel, il est non fonctionnel.
La colonne "split" de `data/metadata/recordings.parquet` est calculée UNE SEULE FOIS
par `scripts/preprocess.py` (`split_sc_by_subject`/`split_st_by_condition`), et
`split_st_by_condition()` assigne **tous** les enregistrements ST à split="test"
de façon permanente.
Demander split="train" sur la composition "sc_plus_st" ne retournerait donc JAMAIS aucune nuit ST
(seulement les nuits SC-train), ce qui revient exactement à un entraînement SC seul,
pas un test de l'hypothèse qu'on veut vérifier ici.

Pour tester la vraie question sans toucher au fichier `recordings.parquet` partagé par
toute l'équipe (ceci est juste une analyse ponctuelle, pas une
modification du pipeline officiel), ce script :

  1. Charge `recordings.parquet` tel quel, puis construit une copie EN MÉMOIRE
     (jamais sauvegardée sur disque) où la colonne "split" de 11 des 22 sujets
     ST est changée de "test" à "train" (les 2 nuits (placebo ET temazépam)
     d'un même sujet vont toujours ensemble, jamais séparées, pour éviter toute
     fuite).
     Les 11 sujets ST restants gardent split="test" inchangé, ce sont eux qui servent de jeu d'évaluation
     "tenu à l'écart" (held-out), pour une comparaison équitable avant/après.

  2. Répartition déterministe et reproductible (donc pas aléatoire): sujets ST triés
     par subject_id, un sujet sur deux va dans le groupe "ajouté à l'entraînement",
     l'autre dans le groupe "tenu à l'écart", 11/11 sur les 22
     sujets. Aucune stratification par âge/sexe (simplification assumée pour
     cette analyse exploratoire,
    mais il serait intéressant de d'explorer ces stratifications dans un futur script).

  3. Recalcule les statistiques de normalisation sur ce nouvel ensemble
     d'entraînement combiné (SC-train + les 11 sujets ST ajoutés), dans un
     fichier séparé (`channel_stats_sc_plus_st.json`), jamais celles calculées
     sur SC-train seul, pour rester cohérent avec les données réellement vues lors de
     l'entraînement.

  4. Entraîne un nouveau modèle dit "combiné" par famille (les 7 modèles du
     projet, canal eeg_eog uniquement), dans un répertoire de checkpoints
     séparé (`results/runs_sc_plus_st/`), et le compare au modèle OFFICIEL
     déjà entraîné sur SC seul (`results/runs/`, aucun réentraînement
     nécessaire pour celui-ci), les deux évalués sur EXACTEMENT les mêmes 11
     sujets ST tenus à l'écart, pour une comparaison apples-to-apples.

     TinySleepNet et Mamba ont un contrat `forward()` différent (voir leurs
     modules respectifs) et ne passent donc PAS par
     `run_experiment.train_or_load_model()`/`evaluate()` comme les 5 autres
     modèles - ils réutilisent directement les fonctions dédiées de
     `scripts/12_train_tinysleepnet.py`/`scripts/13_train_mamba_sleep.py`
     (voir `run_for_model_tinysleepnet()`/`run_for_model_mamba()` plus bas),
     généralisées pour accepter les mêmes surcharges
     `train_on`/`runs_dir`/`channel_stats_path`/`recordings_df` que
     `run_experiment.py`

     Mamba nécessite `mamba_ssm` (Linux/WSL2 uniquement, voir le docstring de
     scripts/13_train_mamba_sleep.py): Si absent (ex. lancé depuis Windows),
     ce script saute Mamba avec un message clair plutôt que de planter,
     les 6 autres modèles restent couverts

Ne modifie JAMAIS `data/metadata/recordings.parquet` sur disque, ni
`configs/data/sc_plus_st.yaml`.
Réutilise le cache officiel `data/processed/` tel quel (aucun changement de prétraitement ici,
contrairement au script scripts/08_wake_trim_sensitivity.py).

Produit: `results/sc_plus_st_experiment.csv`.

Usage (depuis la racine du projet, avec le venv actif):
    python scripts/09_sc_plus_st_experiment.py
"""

import importlib
import sys
from pathlib import Path

import pandas as pd
import torch

sys.stdout.reconfigure(encoding="utf-8")

sys.path.insert(0, str(Path(__file__).resolve().parent))
import run_experiment  # noqa: E402

from sleep_rem.data.composition import load_epochs_for_records, load_recordings_index  # noqa: E402
from sleep_rem.data.normalization import compute_channel_stats, save_channel_stats  # noqa: E402

# Modules numérotés -> pas des identifiants Python valides pour `import ... as`,
# importlib.import_module() avec le nom en chaîne fonctionne très bien (testé),
# voir le docstring du module pour pourquoi ces 2 modèles ont besoin de leurs
# propres fonctions d'entraînement/évaluation plutôt que run_experiment.py
tsn = importlib.import_module("12_train_tinysleepnet")
mamba_script = importlib.import_module("13_train_mamba_sleep")


def mamba_available() -> bool:
    """mamba_ssm (Linux/WSL2 uniquement, voir scripts/13_train_mamba_sleep.py)"""
    try:
        import mamba_ssm  # noqa: F401

        return True
    except ImportError:
        return False

REPO_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = REPO_ROOT / "data"
RESULTS_DIR = REPO_ROOT / "results"
COMPARISON_TABLE_PATH = RESULTS_DIR / "comparison_table.csv"
OUT_PATH = RESULTS_DIR / "sc_plus_st_experiment.csv"

COMBINED_CHANNEL_STATS_PATH = DATA_DIR / "metadata" / "channel_stats_sc_plus_st.json"
COMBINED_RUNS_DIR = RESULTS_DIR / "runs_sc_plus_st"

CHANNELS = "eeg_eog"
MODEL_ORDER = ["classical_lr", "classical_rf", "xgboost", "cnn1d", "attnsleep", "tinysleepnet", "mamba"]
METRIC_COLUMNS = ["macro_f1", "rem_precision", "rem_recall", "rem_f1", "kappa", "accuracy"]


def split_st_subjects(recordings: pd.DataFrame) -> tuple[list, list]:
    """
    Ici on fait la répartition déterministe 11/11 des 22 sujets ST:
    Triés par subject_id, un sujet sur deux ajouté à l'entraînement, l'autre tenu à l'écart pour l'évaluation
    """
    st_subjects = sorted(recordings.loc[recordings["dataset"] == "ST", "subject_id"].unique())
    if len(st_subjects) != 22:
        raise RuntimeError(f"{len(st_subjects)} sujets ST trouvés, 22 attendus.")
    train_subjects = st_subjects[0::2]
    heldout_subjects = st_subjects[1::2]
    return train_subjects, heldout_subjects


def build_modified_recordings(recordings: pd.DataFrame, st_train_subjects: list) -> pd.DataFrame:
    """
    Copie EN MÉMOIRE de `recordings` où les nuits des sujets ST de
    `st_train_subjects` passent de split="test" à split="train".
    Ne touche jamais le fichier 'recordings.parquet' présemt sur le disque.
    """
    modified = recordings.copy()
    mask = (modified["dataset"] == "ST") & (modified["subject_id"].isin(st_train_subjects))
    modified.loc[mask, "split"] = "train"
    return modified


def compute_combined_channel_stats(modified_recordings: pd.DataFrame) -> None:
    """
    Calcule les statistiques de normalisation sur le NOUVEL ensemble
    d'entraînement combiné (SC-train + sujets ST ajoutés), pas sur SC-train seul
    (voir preprocess.py::compute_and_save_channel_stats, qui filtre
    dataset=="SC" en dur et ne convient donc pas ici).
    """
    if COMBINED_CHANNEL_STATS_PATH.exists():
        print(f"  -> {COMBINED_CHANNEL_STATS_PATH.name} déjà présent, calcul sauté.")
        return
    train_record_ids = modified_recordings.loc[modified_recordings["split"] == "train", "record_id"].tolist()
    arrays = load_epochs_for_records(train_record_ids, channel_config=CHANNELS, normalize=False)
    stats = compute_channel_stats(arrays["signals"])
    save_channel_stats(stats, COMBINED_CHANNEL_STATS_PATH)
    print(f"  -> Statistiques calculées sur {len(train_record_ids)} nuits (SC-train + ST ajouté) : {stats}")


def load_baseline_sc_row(model_name: str) -> dict:
    """
    Recopie la ligne SC-test officielle (train_on=sc, eval_on=sc) depuis
    comparison_table.csv, pas besoin de la recalculer, le modèle officiel SC-only
    n'a pas changé
    """
    table = pd.read_csv(COMPARISON_TABLE_PATH)
    row = table[(table["model"] == model_name) & (table["channels"] == CHANNELS) & (table["train_on"] == "sc") & (table["eval_on"] == "sc")]
    if len(row) != 1:
        raise RuntimeError(f"{len(row)} ligne(s) trouvée(s) pour {model_name}/sc/sc dans comparison_table.csv, 1 attendue.")
    return row.iloc[0][METRIC_COLUMNS].to_dict()


def run_for_model(model_name: str, device: str, modified_recordings: pd.DataFrame) -> list[dict]:
    rows = []

    # --- Baseline officiel (SC seul), aucun réentraînement: Charge le checkpoint existant ---
    baseline_estimator, family, _ = run_experiment.train_or_load_model(model_name, CHANNELS, "sc", device, force=False)

    rows.append({"model": model_name, "channels": CHANNELS, "train_on": "sc", "eval_on": "sc", **load_baseline_sc_row(model_name)})

    for eval_on, label in [("st_placebo", "st_placebo_heldout"), ("st_temazepam", "st_temazepam_heldout")]:
        metrics = run_experiment.evaluate(baseline_estimator, family, CHANNELS, eval_on, device, recordings_df=modified_recordings)
        rows.append({"model": model_name, "channels": CHANNELS, "train_on": "sc", "eval_on": label, **{c: metrics[c] for c in METRIC_COLUMNS}})

    # --- Modèle combiné (SC + 11 sujets ST), entraîné avec les stats combinées ---
    combined_estimator, family, _ = run_experiment.train_or_load_model(
        model_name, CHANNELS, "sc_plus_st", device, force=False,
        runs_dir=COMBINED_RUNS_DIR, channel_stats_path=COMBINED_CHANNEL_STATS_PATH, recordings_df=modified_recordings,
    )

    for eval_on, label in [("sc", "sc"), ("st_placebo", "st_placebo_heldout"), ("st_temazepam", "st_temazepam_heldout")]:
        metrics = run_experiment.evaluate(
            combined_estimator, family, CHANNELS, eval_on, device,
            channel_stats_path=COMBINED_CHANNEL_STATS_PATH, recordings_df=modified_recordings,
        )
        rows.append({"model": model_name, "channels": CHANNELS, "train_on": "sc_plus_st", "eval_on": label, **{c: metrics[c] for c in METRIC_COLUMNS}})

    return rows


def run_for_model_tinysleepnet(device: str, modified_recordings: pd.DataFrame) -> list[dict]:
    """
    Même logique que run_for_model(), mais via les fonctions dédiées du script
    scripts/12_train_tinysleepnet.py (contrat forward() différent, pas
    compatible avec run_experiment.train_or_load_model()/evaluate(), voir
    docstring du module)
    """
    model_name = tsn.MODEL_NAME
    rows = []

    baseline_model = tsn.train_tinysleepnet(CHANNELS, device, force=False)
    rows.append({"model": model_name, "channels": CHANNELS, "train_on": "sc", "eval_on": "sc", **load_baseline_sc_row(model_name)})

    for eval_on, label in [("st_placebo", "st_placebo_heldout"), ("st_temazepam", "st_temazepam_heldout")]:
        metrics = tsn.evaluate_tinysleepnet(baseline_model, CHANNELS, eval_on, device, recordings_df=modified_recordings)
        rows.append({"model": model_name, "channels": CHANNELS, "train_on": "sc", "eval_on": label, **{c: metrics[c] for c in METRIC_COLUMNS}})

    combined_model = tsn.train_tinysleepnet(
        CHANNELS, device, force=False, train_on="sc_plus_st",
        runs_dir=COMBINED_RUNS_DIR, channel_stats_path=COMBINED_CHANNEL_STATS_PATH, recordings_df=modified_recordings,
    )

    for eval_on, label in [("sc", "sc"), ("st_placebo", "st_placebo_heldout"), ("st_temazepam", "st_temazepam_heldout")]:
        metrics = tsn.evaluate_tinysleepnet(
            combined_model, CHANNELS, eval_on, device,
            channel_stats_path=COMBINED_CHANNEL_STATS_PATH, recordings_df=modified_recordings,
        )
        rows.append({"model": model_name, "channels": CHANNELS, "train_on": "sc_plus_st", "eval_on": label, **{c: metrics[c] for c in METRIC_COLUMNS}})

    return rows


def run_for_model_mamba(device: str, modified_recordings: pd.DataFrame) -> list[dict]:
    """
    Même logique que run_for_model_tinysleepnet(), via scripts/13_train_mamba_sleep.py
    Appelant responsable de vérifier mamba_available() avant d'appeler cette fonction
    (voir main())
    """
    model_name = mamba_script.MODEL_NAME
    rows = []

    baseline_model = mamba_script.train_mamba(CHANNELS, device, force=False)
    rows.append({"model": model_name, "channels": CHANNELS, "train_on": "sc", "eval_on": "sc", **load_baseline_sc_row(model_name)})

    for eval_on, label in [("st_placebo", "st_placebo_heldout"), ("st_temazepam", "st_temazepam_heldout")]:
        metrics = mamba_script.evaluate_mamba(baseline_model, CHANNELS, eval_on, device, recordings_df=modified_recordings)
        rows.append({"model": model_name, "channels": CHANNELS, "train_on": "sc", "eval_on": label, **{c: metrics[c] for c in METRIC_COLUMNS}})

    combined_model = mamba_script.train_mamba(
        CHANNELS, device, force=False, train_on="sc_plus_st",
        runs_dir=COMBINED_RUNS_DIR, channel_stats_path=COMBINED_CHANNEL_STATS_PATH, recordings_df=modified_recordings,
    )

    for eval_on, label in [("sc", "sc"), ("st_placebo", "st_placebo_heldout"), ("st_temazepam", "st_temazepam_heldout")]:
        metrics = mamba_script.evaluate_mamba(
            combined_model, CHANNELS, eval_on, device,
            channel_stats_path=COMBINED_CHANNEL_STATS_PATH, recordings_df=modified_recordings,
        )
        rows.append({"model": model_name, "channels": CHANNELS, "train_on": "sc_plus_st", "eval_on": label, **{c: metrics[c] for c in METRIC_COLUMNS}})

    return rows


def main() -> None:
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Device : {device}")

    recordings = load_recordings_index()
    st_train_subjects, st_heldout_subjects = split_st_subjects(recordings)
    print(f"Sujets ST ajoutés à l'entraînement ({len(st_train_subjects)}) : {st_train_subjects}")
    print(f"Sujets ST tenus à l'écart pour l'évaluation ({len(st_heldout_subjects)}) : {st_heldout_subjects}")

    modified_recordings = build_modified_recordings(recordings, st_train_subjects)
    compute_combined_channel_stats(modified_recordings)

    results = []
    for model_name in MODEL_ORDER:
        if model_name == "mamba" and not mamba_available():
            print("\n=== mamba === SAUTÉ (mamba_ssm non installé - relancer ce script depuis WSL2, voir scripts/13_train_mamba_sleep.py)")
            continue

        print(f"\n=== {model_name} ===")
        if model_name == "tinysleepnet":
            results.extend(run_for_model_tinysleepnet(device, modified_recordings))
        elif model_name == "mamba":
            results.extend(run_for_model_mamba(device, modified_recordings))
        else:
            results.extend(run_for_model(model_name, device, modified_recordings))

    table = pd.DataFrame(results).sort_values(by=["model", "train_on", "eval_on"], ignore_index=True)
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(OUT_PATH, index=False)
    print(f"\nRésultats écrits dans {OUT_PATH}")
    print(table.to_string(index=False))


if __name__ == "__main__":
    main()
