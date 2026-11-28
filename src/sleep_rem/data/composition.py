"""Transforme une "composition" de dataset (exemple: "sc", "st_placebo") + un split
(exemple: "train") + une config de canaux (exempe: "eeg_eog") en données directement
utilisables par un modèle, que ce soit une matrice de features 2D (pour la
baseline classique / XGBoost) ou un `torch.utils.data.Dataset` (pour CNN1D /
AttnSleep).

C'est le point de passage commun aux 3 pistes du Milestone 3: Chacune appelle
`get_split_arrays(...)` (ou `get_split_dataset(...)` côté PyTorch) plutôt que de
réinventer sa propre façon de lire le cache, un seul endroit à corriger si la
logique de chargement change.

Vue d'ensemble du flux :
    configs/data/{name}.yaml  →  load_composition_config()
                ↓
    data/metadata/recordings.parquet  →  apply_composition()  →  select_split()
                ↓ (liste de record_id)
    data/processed/<record_id>.npz  →  load_epochs_for_records()
                ↓
    dict {"signals", "labels", "record_id_per_epoch"}  →  get_split_arrays()
                ↓ (optionnel, pour CNN1D/AttnSleep)
    SleepEpochsDataset  →  get_split_dataset()
"""

from pathlib import Path

import numpy as np
import pandas as pd
import torch
import yaml

from sleep_rem.config import CHANNEL_CONFIGS
from sleep_rem.data.normalization import load_channel_stats, normalize_signals
from sleep_rem.data.paths import load_dataset_root

# Chemins par défaut, calculés une fois depuis l'emplacement de ce fichier
# (src/sleep_rem/data/composition.py), pour que les fonctions marchent peu
# importe le dossier depuis lequel le code appelant est lancé. Chaque fonction
# accepte quand même ces chemins en paramètre optionnel, pour rester testable
# avec des dossiers temporaires (tmp_path) sans toucher au vrai dataset.
REPO_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_CONFIGS_DIR = REPO_ROOT / "configs"
DEFAULT_CACHE_DIR = REPO_ROOT / "data" / "processed"
DEFAULT_RECORDINGS_PATH = REPO_ROOT / "data" / "metadata" / "recordings.parquet"
DEFAULT_CHANNEL_STATS_PATH = REPO_ROOT / "data" / "metadata" / "channel_stats.json"


def load_recordings_index(path: Path = DEFAULT_RECORDINGS_PATH) -> pd.DataFrame:
    """Relit `recordings.parquet` depuis le disque et reconvertit les colonnes de
    chemin (stockées en texte dans le parquet) en vrais objets `Path`.

    Anciennement dans scripts/preprocess.py, déplacée ici pour que ce module
    (du "vrai" code de package, réutilisé par les 3 pistes) n'ait pas besoin de
    dépendre d'un script en ligne de commande. scripts/preprocess.py importe
    maintenant cette fonction d'ici plutôt que de la redéfinir.

    Important (correction du 2026-11-19, suite à la revue de Mathieu):
    `psg_path`/`hyp_path` sont stockés dans le parquet comme des chemins RELATIFS à
    `dataset_root` (voir scripts/preprocess.py::build_and_save_recordings_index), pas
    des chemins absolus, sinon le fichier contiendrait le chemin Windows local de la
    personne qui l'a généré, ce qui planterait chez un autre
    après un `git pull` puisque recordings.parquet est versionné dans le repo. On les
    recombine donc ici avec `dataset_root` (lu depuis configs/paths.local.yaml, propre
    à chaque machine) pour redonner des chemins absolus utilisables, exactement comme
    avant ce correctif du point de vue du code appelant
    """
    if not path.exists():
        raise FileNotFoundError(f"{path} introuvable - lancer scripts/preprocess.py d'abord.")

    df = pd.read_parquet(path)
    dataset_root = load_dataset_root()
    df["psg_path"] = df["psg_path"].apply(lambda relative: dataset_root / relative)
    df["hyp_path"] = df["hyp_path"].apply(lambda relative: dataset_root / relative)
    return df


def load_composition_config(name: str, configs_dir: Path = DEFAULT_CONFIGS_DIR) -> dict:
    """Lit `configs/data/{name}.yaml` (exemple: name="sc" lit configs/data/sc.yaml).

    Chaque fichier a 2 clés :
      - "filter" : une chaîne de requête pandas (exemple: "dataset == 'SC'"), passée
        telle quelle à DataFrame.query() dans apply_composition().
      - "split" : soit "train_val_test" (cette composition a de vrais splits
        train/val/test, exemple: SC), soit "test_only" (cette composition ne sert
        QUE de jeu de test de généralisation, exemple: ST, voir select_split() pour
        comment cette distinction est utilisée).

    Ajouter une nouvelle composition (exemple: un "sc_plus_st.yaml" déjà présent, ou
    un futur fichier) ne demande aucun changement de code ici, juste un nouveau
    fichier YAML dans configs/data/.
    """
    path = configs_dir / "data" / f"{name}.yaml"
    if not path.exists():
        raise FileNotFoundError(f"{path} introuvable - compositions disponibles dans {configs_dir / 'data'}")

    with open(path, encoding="utf-8") as f:
        config = yaml.safe_load(f)
    return config


def apply_composition(recordings_df: pd.DataFrame, config: dict) -> pd.DataFrame:
    """Filtre `recordings_df` selon `config["filter"]` (exemple: "dataset == 'SC'").

    DataFrame.query() accepte directement une chaîne de condition pandas, c'est
    volontairement une fonction d'une seule ligne : toute la "logique" vit dans
    le fichier YAML (configs/data/*.yaml), pas dans du code Python à modifier
    pour chaque nouvelle composition.
    """
    return recordings_df.query(config["filter"])


def select_split(filtered_df: pd.DataFrame, split: str, config: dict) -> pd.DataFrame:
    """Filtre encore `filtered_df` pour ne garder que les lignes d'un split donné
    ("train", "val", ou "test", voir la colonne "split" de recordings.parquet,
    remplie par src/sleep_rem/data/splits.py au Jalon 2).

    Garde-fou important : si `config["split"] == "test_only"` (exemple: ST, voir
    load_composition_config), demander "train" ou "val" lève une erreur plutôt
    que de silencieusement retourner un DataFrame vide. Sans ce garde-fou, un
    bug d'appel (exemple: demander "train" sur du ST par erreur de copier-coller)
    pourrait passer inaperçu, il ne devrait JAMAIS y avoir d'entraînement sur
    ST, seulement de l'évaluation.
    """
    if config["split"] == "test_only" and split != "test":
        raise ValueError(
            f"Cette composition est 'test_only' (jeu de généralisation uniquement) - "
            f"impossible de demander split='{split}'. Seul split='test' est permis."
        )
    return filtered_df[filtered_df["split"] == split]


def load_epochs_for_records(
    record_ids: list[str],
    channel_config: str,
    cache_dir: Path = DEFAULT_CACHE_DIR,
    normalize: bool = True,
    channel_stats_path: Path = DEFAULT_CHANNEL_STATS_PATH,
) -> dict:
    """Charge et concatène les époques de plusieurs nuits déjà en cache
    (data/processed/<record_id>.npz, voir scripts/preprocess.py au Jalon 2).

    Découpe les canaux selon `channel_config` (une clé de CHANNEL_CONFIGS dans
    config.py, exemple "eog_only" → indices [2]). Important : le cache stocke
    TOUJOURS les 3 canaux au complet (EEG Fpz-Cz, EEG Pz-Oz, EOG horizontal),
    le découpage par configuration de canal se fait ICI, à la lecture, pas au
    moment de la mise en cache (comme prévu depuis le Jalon 2 : un seul fichier
    de cache par nuit, peu importe combien de configurations de canaux on finit
    par tester).

    `normalize=True` (par défaut): Standardise chaque canal `(x - moyenne) /
    écart-type`, avec des statistiques calculées UNE SEULE FOIS sur SC-train (voir
    data/normalization.py et scripts/preprocess.py), peu importe quelle composition
    est demandée ici (SC-train/val/test, ST-placebo/temazepam, etc. utilisent
    toujours les MÊMES statistiques, jamais recalculées, pour éviter toute fuite de
    données). `normalize=False` n'existe que pour scripts/preprocess.py lui-même,
    qui en a besoin pour charger les signaux BRUTS de SC-train afin de calculer ces
    statistiques en premier lieu (sinon on aurait besoin des statistiques pour
    calculer les statistiques)

    Retourne un dict :
      - "signals" : (N_époques, n_canaux, 3000) float32
      - "labels" : (N_époques,) int, 0 (non-REM) ou 1 (REM)
      - "record_id_per_epoch" : (N_époques,) str, de quelle nuit vient chaque
        époque, utile pour analyser les erreurs nuit par nuit plus tard.
    """
    if not record_ids:
        raise ValueError("Aucun record_id fourni - la composition/split demandé ne correspond à aucune nuit.")

    if channel_config not in CHANNEL_CONFIGS:
        raise ValueError(f"channel_config inconnu : '{channel_config}'. Valeurs valides : {list(CHANNEL_CONFIGS)}")
    channel_indices = CHANNEL_CONFIGS[channel_config]

    signals_per_record = []
    labels_per_record = []
    record_id_per_epoch = []

    for record_id in record_ids:
        npz_path = cache_dir / f"{record_id}.npz"
        if not npz_path.exists():
            raise FileNotFoundError(f"{npz_path} introuvable - lancer scripts/preprocess.py pour mettre en cache.")

        cached = np.load(npz_path)
        # [:, channel_indices, :] garde tous les époques (premier ":"), seulement
        # les canaux demandés (channel_indices), tout le signal (dernier ":").
        signals_per_record.append(cached["signals"][:, channel_indices, :])
        labels = cached["labels_bin"]
        labels_per_record.append(labels)
        record_id_per_epoch.extend([record_id] * len(labels))

    signals = np.concatenate(signals_per_record, axis=0)

    # Release the individual recording arrays after concatenation.
    # The concatenated array now contains all the required signals.
    del signals_per_record

    if normalize:
        stats = load_channel_stats(channel_stats_path)
        signals = normalize_signals(signals, stats, channel_indices)

    return {
        "signals": signals,
        "labels": np.concatenate(labels_per_record, axis=0),
        "record_id_per_epoch": np.array(record_id_per_epoch),
    }


def get_split_arrays(
    data_config_name: str,
    split: str,
    channel_config: str,
    recordings_df: pd.DataFrame | None = None,
    configs_dir: Path = DEFAULT_CONFIGS_DIR,
    cache_dir: Path = DEFAULT_CACHE_DIR,
    normalize: bool = True,
    channel_stats_path: Path = DEFAULT_CHANNEL_STATS_PATH,
) -> dict:
    """LA fonction à appeler depuis les 3 pistes du Jalon 3 : compose tout ce qui
    précède en un seul appel.

    Exemple d'utilisation (Piste A, baseline classique) :
        arrays = get_split_arrays("sc", "train", "eeg_only")
        X = build_feature_matrix(arrays["signals"], CHANNEL_NAMES_EEG_ONLY)
        y = arrays["labels"]

    `recordings_df` est optionnel : si non fourni, on relit recordings.parquet
    depuis le disque (load_recordings_index()), le paramètre existe surtout
    pour les tests (passer un DataFrame factice) et pour éviter de relire le
    parquet à chaque appel si on enchaîne plusieurs appels (exemple: train puis val
    puis test) dans un même script.

    `normalize`/`channel_stats_path` sont relayés tels quels à
    load_epochs_for_records() (voir ce fichier), par défaut, TOUTE composition
    (SC comme ST) est normalisée avec les MÊMES statistiques (calculées une seule
    fois sur SC-train), jamais recalculées localement
    """
    config = load_composition_config(data_config_name, configs_dir)

    if recordings_df is None:
        recordings_df = load_recordings_index()

    filtered = apply_composition(recordings_df, config)
    selected = select_split(filtered, split, config)

    record_ids = selected["record_id"].tolist()
    return load_epochs_for_records(
        record_ids, channel_config, cache_dir, normalize=normalize, channel_stats_path=channel_stats_path
    )


class SleepEpochsDataset(torch.utils.data.Dataset):
    """Enveloppe un tableau de signaux + labels dans un `torch.utils.data.Dataset`,
    pour les pistes CNN1D et AttnSleep (qui ont toutes les deux besoin d'un
    `DataLoader` PyTorch, pas d'une matrice de features 2D comme la piste A).

    Volontairement un simple conteneur en mémoire (pas de chargement "paresseux"
    depuis le disque) : nos signaux tiennent largement en RAM (voir Jalon 2, le
    cache complet des 197 nuits fait 3.4 GB sur disque, bien moins une fois
    filtré à un seul split/une seule config de canal), donc inutile de complexifier.
    """

    def __init__(self, signals: np.ndarray, labels: np.ndarray):
        # .float() : les modèles PyTorch attendent du float32 en entrée.
        # .long() : nn.CrossEntropyLoss attend des labels en int64 (long), pas int32.
        self.signals = torch.from_numpy(signals).float()
        self.labels = torch.from_numpy(labels).long()

    def __len__(self) -> int:
        return len(self.labels)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        return self.signals[idx], self.labels[idx]


def get_split_dataset(data_config_name: str, split: str, channel_config: str, **kwargs) -> SleepEpochsDataset:
    """Même chose que get_split_arrays(), mais retourne directement un
    SleepEpochsDataset prêt pour un DataLoader, le point d'entrée pour les
    pistes CNN1D et AttnSleep plutôt que la matrice numpy brute.

    `**kwargs` relaie `recordings_df`/`configs_dir`/`cache_dir`/`normalize`/
    `channel_stats_path` à get_split_arrays() si besoin (exemple: dans les tests).
    """
    arrays = get_split_arrays(data_config_name, split, channel_config, **kwargs)
    return SleepEpochsDataset(arrays["signals"], arrays["labels"])
