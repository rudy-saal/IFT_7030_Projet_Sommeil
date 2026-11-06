"""EDF+PSG + Hypnogram -> 30s epochs aligned to annotations.

build_record_arrays() est la fonction qu'on appellera depuis l'extérieur de ce
fichier (le notebook de vérification à l'étape 11, puis plus tard le cache du
Jalon 2) : elle compose toutes les étapes précédentes en un seul appel.
"""

from pathlib import Path

import mne
import numpy as np

from sleep_rem.config import CHANNEL_NAMES, EPOCH_LEN, EPOCH_SEC, FS_HZ, STAGE_TO_BINARY, WAKE_BUFFER_MIN


def find_hypnogram_path(psg_path: Path) -> Path:
    """Trouve le fichier Hypnogram (annotations) qui correspond à un fichier PSG donné

    Dans notre dataset, le fichier PSG et son Hypnogram ne partagent PAS exactement le même nom, seuls les 7 premiers
    caractères (étude + sujet + nuit) sont identiques; le 8e caractère (la lettre du "scoreur",
    la personne ou l'algorithme qui a annoté le sommeil cette nuit-là) est différent. Exemples réels trouvés dans le dataset :

        SC4001E0-PSG.edf   correspond à   SC4001EC-Hypnogram.edf   (scoreur "C", pas "0")
        ST7011J0-PSG.edf   correspond à   ST7011JP-Hypnogram.edf   (scoreur "P", pas "0")

    On ne peut donc pas juste remplacer "-PSG.edf" par "-Hypnogram.edf" dans le nom
    de fichier, il faut donc chercher, dans le même dossier, un fichier dont le nom
    commence par les mêmes 7 caractères et finit par "-Hypnogram.edf".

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


def segment_epochs(raw: mne.io.Raw) -> dict:
    """Découpe le signal d'un enregistrement en époques de 30 secondes, alignées sur
    le hypnogramme, et retourne un dictionnaire avec tout ce dont on a besoin ensuite

    "1 bloc d'annotation = 1 époque" n'est pas vrai :
    à l'étape 3, on a découvert avec de vraies données que les blocs d'annotation
    du hypnogramme ne durent PAS toujours exactement 30 secondes, un seul bloc
    peut représenter PLUSIEURS minutes (voire PLUSIEURS HEURES) d'un même stade
    Exemple: Un bloc "Sleep stage 2" qui dure 450 secondes représente en réalité
    450 / 30 = 15 époques identiques à la suite, pas une seule. On a aussi vérifié
    que ces durées sont TOUJOURS des multiples exacts de 30s dans ce dataset (pas de
    bloc de 35s ou 47s qui tomberait entre deux époques), donc au moins la division ci-dessous
    donne toujours un nombre entier d'époques, sans reste à gérer

    Retourne un dict avec 4 tableaux numpy, tous de la même longueur (une entrée par époque gardée) :
      - "signals"      : forme (n_époques, n_canaux, EPOCH_LEN) - Le signal brut
      - "labels_bin"   : forme (n_époques,) - 0 (non-REM) ou 1 (REM), via STAGE_TO_BINARY
      - "stage_labels" : forme (n_époques,) - Le stade BRUT, ex. "Sleep stage W"
                         (gardé en plus du label binaire : trim_wake_buffer(), à
                         l'étape suivante, a besoin de savoir précisément où est le
                         Wake, information perdue une fois qu'on a fusionné
                         Wake+N1+N2+N3+N4 ensemble dans labels_bin)
      - "onsets_sec"   : forme (n_époques,) - l'instant (en secondes depuis le début
                         de l'enregistrement) où chaque époque commence
    """
    # On récupère TOUT le signal (les 3 canaux) une seule fois, plutôt que de le
    # redemander à mne pour chaque époque, c'est bien plus rapide puisqu'on a déjà
    # toutes les données en mémoire (preload=True dans load_raw_and_annotations).
    full_signal = get_channel_data(raw, CHANNEL_NAMES)  # Forme : (n_canaux, n_échantillons)

    signals, labels_bin, stage_labels, onsets_sec = [], [], [], []
    n_skipped_unmapped = 0  # Compteur pour le résumé affiché à la fin (époques Movement/"?")
    n_skipped_out_of_bounds = 0  # Compteur pour les époques qui dépasseraient la fin du signal

    # raw.annotations contient 3 listes parallèles (même longueur, même ordre) :
    # onset (quand le bloc commence), duration (combien de temps il dure), et
    # description (le stade, ex. "Sleep stage R").
    # zip() les parcourt les 3 ensemble
    for block_onset, block_duration, stage in zip(
        raw.annotations.onset, raw.annotations.duration, raw.annotations.description
    ):
        # On ignore tout de suite les blocs dont le stade n'est pas un de ceux qu'on
        # sait interpréter (Movement, "Sleep stage ?", ou tout padding ajouté par
        # mne/le fichier source), voir STAGE_TO_BINARY dans config.py.
        if stage not in STAGE_TO_BINARY:
            # On compte quand même COMBIEN d'époques ce bloc aurait représenté, pour
            # avoir un résumé utile à la fin (voir le print plus bas)
            n_skipped_unmapped += int(round(block_duration / EPOCH_SEC))
            continue

        # Un bloc de 450s = 15 époques de 30s à la suite. On les génère une par une.
        n_sub_epochs = int(round(block_duration / EPOCH_SEC))
        for k in range(n_sub_epochs):
            epoch_onset_sec = block_onset + k * EPOCH_SEC
            start_sample = int(round(epoch_onset_sec * FS_HZ)) # Premier sample de l'époque
            end_sample = start_sample + EPOCH_LEN

            # Vérification défensive : même si on a vérifié (étape 8, et juste avant
            # d'écrire ce code) que mne tronque déjà tout seul les annotations qui
            # dépasseraient la fin réelle du signal, on se protège quand même ici au
            # cas où un autre enregistrement du dataset se comporterait différemment,
            # mieux vaut sauter une époque incomplète que planter ou lire des données
            # invalides en dehors du tableau
            if end_sample > full_signal.shape[1]:
                n_skipped_out_of_bounds += 1
                continue

            signals.append(full_signal[:, start_sample:end_sample])
            labels_bin.append(STAGE_TO_BINARY[stage])
            stage_labels.append(stage)
            onsets_sec.append(epoch_onset_sec)

    if n_skipped_unmapped or n_skipped_out_of_bounds:
        print(
            f"segment_epochs: {n_skipped_unmapped} époque(s) ignorée(s) (stade non "
            f"mappé, ex. Movement/'?'), {n_skipped_out_of_bounds} ignorée(s) "
            "(dépasseraient la fin du signal)."
        )

    return {
        # np.stack empile une liste de tableaux 2D (n_canaux, EPOCH_LEN) en un seul
        # tableau 3D (n_époques, n_canaux, EPOCH_LEN).
        "signals": np.stack(signals),
        "labels_bin": np.array(labels_bin),
        "stage_labels": np.array(stage_labels),
        "onsets_sec": np.array(onsets_sec),
    }


def trim_wake_buffer(epochs: dict, buffer_min: int = WAKE_BUFFER_MIN) -> dict:
    """Coupe l'excès de Wake (éveil) au début et à la fin de la nuit, en ne gardant
    qu'un "coussin" de `buffer_min` minutes de Wake avant le début et après la fin
    de la vraie période de sommeil

    Pourquoi on fait ça: certaines nuits ont des HEURES de Wake avant que le sujet s'endorme
    (on l'a vu concrètement à l'étape 8 : 8.5h de Wake au tout début d'un fichier
    SC !). Si on gardait tout ça, le dataset serait écrasé par du Wake qui n'apporte
    pas grand-chose, ce qui aggraverait encore plus le déséquilibre de classes (REM est
    déjà minoritaire, environ 5-20% des époques). Mais on ne veut pas non plus TOUT
    supprimer le Wake: Garder un peu de contexte avant/après le sommeil reste utile.

    Argument IMPORTANT, CECI DOIT utiliser `epochs["stage_labels"]` (les labels de
    stade BRUTS, ex. "Sleep stage W", "Sleep stage 2", "Sleep stage R"), PAS
    `epochs["labels_bin"]` (0/1).
    Le piège qu'on avait identifié dès la planification de cette étape:
    STAGE_TO_BINARY fusionne Wake ET tout le sommeil NREM (N1 à N4)
    dans la même classe "0".
    Si on cherchait "la première époque non-Wake" en se basant sur labels_bin,
    on tomberait en réalité sur la première époque REM (la seule classe "1"),
    pas sur la première époque de sommeil (W ou N1/N2/N3/N4 seraient tous les deux "0", donc indistinguables),
    ce qui couperait beaucoup trop, en supprimant par erreur tout le sommeil NREM qui précède le premier REM
    de la nuit. D'où l'utilisation des stage_labels bruts ci-dessous.

    Retourne un nouveau dict de même forme que celui de segment_epochs(), mais
    raccourci (moins d'époques), avec les 4 tableaux toujours parfaitement alignés
    entre eux (même nombre d'époques, mêmes indices)
    """
    stage_labels = epochs["stage_labels"]

    # Tableau de booléens, une entrée par époque: True si cette époque est du Wake.
    is_wake = stage_labels == "Sleep stage W"

    # np.where(~is_wake) retourne les INDEX des époques qui ne sont PAS du Wake
    # (donc : N1, N2, N3, N4, ou R, toute la vraie période de sommeil).
    non_wake_indices = np.where(~is_wake)[0]
    if len(non_wake_indices) == 0:
        # Ne devrait jamais arriver sur un enregistrement avec du vrai sommeil, mais
        # mieux vaut un message clair que de continuer avec un résultat vide/faux.
        raise ValueError("Aucune époque de sommeil (non-Wake) trouvée, impossible de déterminer où trimmer.")

    first_sleep_epoch = non_wake_indices[0]  # index de la 1ere époque de sommeil
    last_sleep_epoch = non_wake_indices[-1]  # index de la dernière époque de sommeil

    # Convertit "buffer_min minutes" en "nombre d'époques de 30s" équivalent.
    # Ex. 30 minutes = 1800 secondes = 1800 / 30 = 60 époques.
    buffer_n_epochs = int(round(buffer_min * 60 / EPOCH_SEC))

    # On garde buffer_n_epochs de Wake AVANT la 1ère époque de sommeil, et
    # buffer_n_epochs de Wake APRÈS la dernière.
    # max(0, ...) et min(len, ...) empêchent de sortir du tableau si l'enregistrement
    # a moins de buffer_min minutes de Wake disponibles à cet endroit (on garde alors tout ce qu'il y a)
    start = max(0, first_sleep_epoch - buffer_n_epochs)
    # +1 sur last_sleep_epoch car c'est un index inclus (on veut GARDER cette
    # époque-là elle-même, pas seulement celles d'après)
    end = min(len(stage_labels), last_sleep_epoch + 1 + buffer_n_epochs)

    # On applique EXACTEMENT la même tranche [start:end] aux 4 tableaux, afin
    # qu'ils restent alignés entre eux après le découpage.
    return {
        "signals": epochs["signals"][start:end],
        "labels_bin": epochs["labels_bin"][start:end],
        "stage_labels": epochs["stage_labels"][start:end],
        "onsets_sec": epochs["onsets_sec"][start:end],
    }


def build_record_arrays(psg_path: Path, hyp_path: Path | None = None) -> dict:
    """Pipeline COMPLET pour UN enregistrement: Du fichier EDF brut jusqu'aux
    époques de 30s prêtes à l'emploi, triées et nettoyées

    Compose, dans l'ordre, tout ce qu'on a construit aux étapes 6 à 9 :
    load_raw_and_annotations -> segment_epochs (qui appelle get_channel_data en
    interne) -> trim_wake_buffer.

    C'est la seule fonction de ce fichier qu'on a vraiment besoin d'appeler depuis l'extérieur
    (le notebook de vérification de l'étape 11, puis le script de cache du Jalon 2),
    les autres (find_hypnogram_path, load_raw_and_annotations, etc.) sont des briques internes,
    utiles surtout pour les tester une par une (ce qu'on a fait aux étapes précédentes).

    `hyp_path` est OPTIONNEL : si on ne le précise pas, on utilise
    find_hypnogram_path() (de l'étape 5) pour le retrouver automatiquement à partir du
    chemin du PSG. Pratique pour le Jalon 2, où on n'aura qu'une liste de fichiers
    PSG à traiter, pas les paires PSG/Hypnogram déjà préparées à l'avance.

    Retourne un dict avec TOUT ce dont les étapes suivantes (visualisation, mise en cache) ont besoin :
      - "signals", "labels_bin", "stage_labels", "onsets_sec" : comme segment_epochs()/
        trim_wake_buffer(), mais après le découpage ET le trim du Wake en trop.
      - "sfreq" : la fréquence d'échantillonnage (devrait toujours valoir FS_HZ = 100,
        mais on la garde explicitement plutôt que de la supposer, au cas où).
      - "channel_names" : l'ordre des canaux dans "signals" (toujours les 3 canaux
        au complet ici - choisir seulement EEG, ou seulement EOG, etc., se fera PLUS
        TARD, au moment de lire le cache, pas ici - voir CHANNEL_CONFIGS dans config.py).
      - "psg_path"/"hyp_path" : gardés pour référence (utile pour savoir, en cas de
        problème, de quel fichier vient telle ou telle époque).
    """
    if hyp_path is None:
        hyp_path = find_hypnogram_path(psg_path)

    raw = load_raw_and_annotations(psg_path, hyp_path)
    epochs = segment_epochs(raw)
    epochs = trim_wake_buffer(epochs)

    return {
        **epochs,  # Unfold "signals", "labels_bin", "stage_labels", "onsets_sec"
        "sfreq": raw.info["sfreq"],
        "channel_names": CHANNEL_NAMES,
        "psg_path": psg_path,
        "hyp_path": hyp_path,
    }
