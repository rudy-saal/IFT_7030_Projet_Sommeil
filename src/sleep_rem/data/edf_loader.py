"""EDF+PSG + Hypnogram -> 30s epochs aligned to annotations.

TODO (reste à écrire, Jalon 1):
- segment_epochs(raw, annotations): walk the TAL annotation list, emit one epoch of
  EPOCH_LEN samples/channel per 30s-aligned annotation block; skip epochs whose stage
  label isn't in STAGE_TO_BINARY (Movement/unscored).
- trim_wake_buffer(signals, labels, onsets, buffer_min=WAKE_BUFFER_MIN): keep only
  buffer_min minutes of Wake epochs on each side of the first/last non-Wake epoch.
- build_record_arrays(psg_path, hyp_path) -> dict: composes the above into one call,
  always returning all 3 channels (EEG Fpz-Cz, EEG Pz-Oz, EOG horizontal) — channel
  slicing for a given CHANNEL_CONFIGS entry happens later, at cache-read time, not here.
"""

from pathlib import Path

import mne
import numpy as np

from sleep_rem.config import CHANNEL_NAMES


def find_hypnogram_path(psg_path: Path) -> Path:
    """Trouve le fichier Hypnogram (annotations) qui correspond à un fichier PSG donné

    Dans notre dataset, le fichier PSG et son Hypnogram ne partagent PAS exactement le même nom, seuls les 7 premiers
    caractères (étude + sujet + nuit) sont identiques; le 8e caractère (la lettre du "scoreur",
    la personne ou l'algorithme qui a annoté le sommeil cette nuit-là) est différent. Exemples réels trouvés dans le dataset :

        SC4001E0-PSG.edf   correspond à   SC4001EC-Hypnogram.edf   (scoreur "C", pas "0")
        ST7011J0-PSG.edf   correspond à   ST7011JP-Hypnogram.edf   (scoreur "P", pas "0")

    On ne peut donc pas juste remplacer "-PSG.edf" par "-Hypnogram.edf" dans le nom
    de fichier, il faut donc chercher, dans le même dossier, un fichier dont le nom
    commence par les mêmes 8 caractères et finit par "-Hypnogram.edf".

    Lève une erreur explicite (plutôt que de deviner silencieusement) si on trouve
    0 ou plus de 1 fichier correspondant, mieux vaut planter clairement que de
    charger le mauvais hypnogramme sans s'en rendre compte
    """
    # .stem enlève l'extension du nom de fichier : "SC4001E0-PSG.edf" -> "SC4001E0-PSG"
    # [:7] garde les 7 premiers caractères : "SC4001E0-PSG" -> "SC4001E"
    prefix = psg_path.stem[:7] # 7 au lieu de 8, car 8 incluerait la lettre du scoreur et rendrait le pattern inutile

    # .glob() cherche, dans le même dossier que le fichier PSG (.parent), tous les
    # fichiers dont le nom commence par `prefix`, suivi de n'importe quoi (*),
    # suivi de la terminaison "-Hypnogram.edf". sorted() rend le résultat déterministe (toujours
    # dans le même ordre), même si l'ordre naturel du système de fichiers varie
    matches = sorted(psg_path.parent.glob(f"{prefix}*-Hypnogram.edf"))

    if len(matches) == 0:
        raise FileNotFoundError(f"Aucun fichier Hypnogram trouvé pour le préfixe '{prefix}' (à côté de {psg_path}).")

    if len(matches) > 1:
        # Ça ne devrait jamais arriver dans ce dataset, mais si ça arrivait, on
        # préfère planter avec un message clair plutôt que de choisir au hasard
        # lequel des fichiers utiliser (ce qui pourrait charger silencieusement
        # les mauvaises annotations).
        raise ValueError(
            f"{len(matches)} fichiers Hypnogram trouvés pour le préfixe '{prefix}' "
            f"(à côté de {psg_path}), alors qu'on en attend exactement 1 : {matches}"
        )

    return matches[0]


def load_raw_and_annotations(psg_path: Path, hyp_path: Path) -> mne.io.Raw:
    """Charge un enregistrement PSG et rattache son hypnogramme (annotations) par dessus

    Retourne un objet `mne.io.Raw` : Ça à l'air que c'est l'objet standard de la librairie
    `mne` qui représente un enregistrement EEG/EOG, il contient à la fois le signal
    brut (accessible via raw.get_data()) ET les annotations qu'on vient d'attacher
    (accessible via raw.annotations).
    On garde cet objet "mne" tel quel ici plutôt que de tout de suite le convertir en tableau numpy,
    car les prochaines étapes (comme get_channel_data, segment_epochs) en ont encore besoin

    Pourquoi `include=CHANNEL_NAMES`: les fichiers PSG de ce dataset contiennent
    aussi d'autres capteurs qu'on n'utilise pas pour l'instant (respiration, température, EMG,
    marqueur d'événement, etc.), et surtout, ces capteurs-là sont enregistrés à des
    fréquences d'échantillonnage DIFFÉRENTES (1 Hz, 10 Hz) de nos 3 canaux cibles
    (100 Hz).
    En demandant à `mne` de ne charger QUE les 3 canaux qui nous intéressent (tous à 100 Hz, confirmé à l'étape 3),
    on évite complètement tout problème de fréquences mélangées, pas besoin de les exclure nous-mêmes après coup

    Pourquoi `preload=True`: ça charge réellement les valeurs du signal en mémoire
    tout de suite (plutôt que juste lire l'en-tête du fichier). On en a besoin ici
    car segment_epochs() (étape suivante) devra lire le signal lui-même, pas
    seulement ses métadonnées.
    """
    # verbose=False : sans ça, mne imprime plusieurs lignes d'info à chaque appel
    raw = mne.io.read_raw_edf(psg_path, include=CHANNEL_NAMES, preload=True, verbose=False)

    # mne.read_annotations() lit le fichier Hypnogram séparément (lui n'a pas de
    # signal, seulement la liste des (onset, duration, description) qu'on a déjà
    # explorée à l'étape 3).
    # raw.set_annotations(...) les attache à l'objet `raw`, pour qu'on puisse ensuite accéder
    # aux deux (signal + annotations) ensemble via le même objet `raw`
    annotations = mne.read_annotations(hyp_path)
    raw.set_annotations(annotations)

    return raw


def get_channel_data(raw: mne.io.Raw, channel_names: list[str] = CHANNEL_NAMES) -> np.ndarray:
    """Extrait le signal brut d'un objet `raw`, pour une liste précise de canaux, dans
    un ORDRE précis (celui de `channel_names`)

    Retourne un tableau numpy de forme (nombre_de_canaux, nombre_d_échantillons),
    c'est ce format dit "brut" (plus simple qu'un objet `mne.io.Raw`) que les prochaines
    étapes (segment_epochs, puis plus tard nos modèles) vont manipuler directement

    Pourquoi l'ORDRE est important: Plus loin dans le projet, CHANNEL_CONFIGS (dans
    config.py) choisit des canaux par INDEX (ex. index 2 = "EOG horizontal") plutôt
    que par nom. Si l'ordre des canaux dans le tableau retourné ne correspondait pas
    à l'ordre de CHANNEL_NAMES, ces index pointeraient vers le mauvais canal sans
    qu'on s'en rende compte, ca serait un bug silencieux particulièrement dangereux.

    On s'assure donc explicitement que l'ordre du tableau retourné correspond toujours
    à l'ordre de `channel_names`, peu importe l'ordre dans lequel `mne` a lui-même
    rangé les canaux en interne

    Pourquoi vérifier les canaux manquants nous-mêmes (plutôt que de laisser mne
    lever sa propre erreur): Un message d'erreur clair, qui dit EXACTEMENT quel(s)
    canal(aux) manque(nt) et quels canaux sont réellement disponibles, est bien plus
    facile à déboguer qu'une erreur générique venant de l'intérieur de `mne`.
    """
    missing_channels = [name for name in channel_names if name not in raw.ch_names]
    if missing_channels:
        raise ValueError(
            f"Canaux demandés introuvables dans l'enregistrement : {missing_channels}. "
            f"Canaux disponibles : {raw.ch_names}"
        )

    # raw.get_data(picks=...) accepte une liste de noms de canaux et retourne les
    # données dans CE MÊME EXACT ordre (pas forcément l'ordre interne de `raw`), c'est
    # précisément la garantie d'ordre dont on a besoin, documentée ci-dessus
    return raw.get_data(picks=channel_names)
