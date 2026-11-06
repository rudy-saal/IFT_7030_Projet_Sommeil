"""Jalon 1, étape clé: On inspecte un vrai fichier EDF (signal + hypnogramme) avant d'écrire
la vraie logique du parsing dans src/sleep_rem/data/edf_loader.py.

Pourquoi ce script : config.py suppose certaines choses qu'on n'a encore jamais
vérifiées avec de vraies données comme :
  - Les noms exacts des canaux ("EEG Fpz-Cz", "EEG Pz-Oz", "EOG horizontal") sont-ils
    écrits EXACTEMENT pareil dans les fichiers SC et dans les fichiers ST ? (espaces,
    majuscules, etc. peuvent différer sans qu'on s'en rende compte)
  - Un "bloc" d'annotation d'un hypnogramme correspond-il à UNE époch de 30 secondes,
    ou à plusieurs minutes consécutives regroupées (cela changerait comment on doit
    découper le signal en époques)?

Au lieu de deviner ou d'inspecter les fichiers manuellement, on charge un vrai fichier SC et
un vrai fichier ST avec la librairie `mne`, et on imprime ce qu'on trouve.
Une fois qu'on a la réponse, on la documente dans config.py (prochaine étape) et
on code segment_epochs() en fonction de ce qui est VRAI.

Usage (depuis la racine du repo, avec le venv activé) :
    python scripts/01_inspect_edf_sample.py
"""

import sys
from pathlib import Path

import mne
import yaml

# Sur Windows, la console n'utilise pas toujours UTF-8 par défaut, ce qui fait
# apparaître les caractères accentués comme des symboles bizarres, voici un petit fix
sys.stdout.reconfigure(encoding="utf-8")

# Les mêmes deux échantillons de référence que dans tests/conftest.py (sc_sample/st_sample)
# on garde les mêmes fichiers tout au long du Milestone 1 afin de rester cohérents
SC_PSG_NAME = "SC4001E0-PSG.edf"
SC_HYP_NAME = "SC4001EC-Hypnogram.edf"  # Petite note : le suffixe de scoreur ("EC") diffère de celui du PSG ("E0")
ST_PSG_NAME = "ST7011J0-PSG.edf"
ST_HYP_NAME = "ST7011JP-Hypnogram.edf"


def load_dataset_root() -> Path:
    """Lit le chemin local du dataset depuis configs/paths.local.yaml (même logique que
    scripts/00_inspect_subject_xls.py, voir ce fichier si vous voulez comprendre en détail)."""
    paths_file = Path(__file__).resolve().parents[1] / "configs" / "paths.local.yaml"
    if not paths_file.exists():
        raise FileNotFoundError(
            f"{paths_file} not found. Fix: Copy configs/paths.example.yaml to "
            "configs/paths.local.yaml and point it at your local dataset copy."
        )
    with open(paths_file, encoding="utf-8") as f:
        config = yaml.safe_load(f)
    return Path(config["dataset_root"])


def inspect_record(psg_path: Path, hyp_path: Path, label: str) -> set[str]:
    """Charge un enregistrement PSG + son hypnogramme, print ce qu'on trouve dedans.

    Retourne l'ensemble des noms de canaux trouvés (set[str]), afin qu'on puisse
    comparer facilement SC vs ST à la fin du script (ex. set_sc == set_st).
    """
    print(f"\n{'=' * 60}")
    print(f"=== {label} ===")
    print(f"{'=' * 60}")

    # preload=False : on ne charge pas encore les données du signal en mémoire, juste
    # l'en-tête (rapide). On n'a pas besoin du signal lui-même pour cette inspection,
    # seulement des noms de canaux et de la fréquence de sampling.
    # verbose=False : évite que `mne` imprime ses propres messages d'info par-dessus les notres.
    raw = mne.io.read_raw_edf(psg_path, preload=False, verbose=False)

    print(f"\nCanaux trouvés ({len(raw.ch_names)}) :")
    for channel in raw.ch_names:
        # repr() plutôt que print() direct : ça montre les guillemets et les espaces
        # invisibles (ex. "EEG Fpz-Cz " avec un espace à la fin se verrait comme tel).
        print(f"  {channel!r}")

    print(f"\nFréquence d'échantillonnage (sfreq) : {raw.info['sfreq']} Hz")
    duration_hours = raw.n_times / raw.info["sfreq"] / 3600
    print(f"Durée totale de l'enregistrement : {duration_hours:.2f} heures ({raw.n_times} échantillons)")

    # Les annotations (hypnogramme) sont lues depuis un fichier SÉPARÉ, puis rattachées
    # au signal. C'est volontairement fait en deux étapes dans le format de Sleep-EDF.
    annotations = mne.read_annotations(hyp_path)
    print(f"\nNombre de blocs d'annotation : {len(annotations)}")

    # Les 15 premiers blocs, pour avoir un aperçu concret du début de la nuit
    print("\nLes 15 premiers blocs (onset en secondes, durée en secondes, stade) :")
    for onset, duration, description in zip(
        annotations.onset[:15], annotations.duration[:15], annotations.description[:15]
    ):
        print(f"  onset={onset:>8.1f}s  duration={duration:>8.1f}s  stade={description!r}")

    # set(...) élimine les doublons: ça nous donne directement la liste des stades
    # DISTINCTS vus dans ce fichier (ex. {"Sleep stage W", "Sleep stage R", ...}),
    # sans avoir à les compter nous-mêmes
    distinct_stages = set(annotations.description)
    print(f"\nStades distincts rencontrés : {sorted(distinct_stages)}")

    distinct_durations = set(annotations.duration)
    print(f"Durées distinctes des blocs d'annotation (en secondes) : {sorted(distinct_durations)}")
    # ^ C'EST LA RÉPONSE À LA QUESTION CLÉ: si cet ensemble contient autre chose que
    # {30.0}, ça veut dire qu'un bloc d'annotation peut couvrir PLUSIEURS époques de
    # 30s d'un coup (ex. "Sleep stage 2" pendant 450s = 15 époques identiques à la
    # suite) - segment_epochs() devra alors découper chaque bloc en tranches de 30s,
    # pas juste traiter "1 bloc = 1 époque".

    # Vérification de cohérence simple: la somme des durées des blocs d'annotation
    # devrait être proche de la durée totale de l'enregistrement (ça ne colle jamais
    # 100% exactement, mais un trop gros écart indiquerait un problème d'alignement).
    total_annotated_sec = sum(annotations.duration)
    print(
        f"\nSomme des durées annotées : {total_annotated_sec / 3600:.2f}h "
        f"vs durée totale de l'enregistrement : {duration_hours:.2f}h"
    )

    return set(raw.ch_names)


def main() -> None:
    dataset_root = load_dataset_root()

    sc_channels = inspect_record(
        dataset_root / "sleep-cassette" / SC_PSG_NAME,
        dataset_root / "sleep-cassette" / SC_HYP_NAME,
        label="Échantillon Sleep Cassette (SC)",
    )
    st_channels = inspect_record(
        dataset_root / "sleep-telemetry" / ST_PSG_NAME,
        dataset_root / "sleep-telemetry" / ST_HYP_NAME,
        label="Échantillon Sleep Telemetry (ST)",
    )

    # La vraie question qu'on se pose depuis le début : est-ce que SC et ST utilisent
    # EXACTEMENT les mêmes chaînes de caractères pour nommer leurs canaux ?
    print(f"\n{'=' * 60}")
    print("=== Comparaison des canaux SC vs ST ===")
    print(f"{'=' * 60}")
    print(f"Canaux présents dans SC seulement : {sc_channels - st_channels}")
    print(f"Canaux présents dans ST seulement : {st_channels - sc_channels}")
    print(f"Canaux communs aux deux : {sorted(sc_channels & st_channels)}")


if __name__ == "__main__":
    main()