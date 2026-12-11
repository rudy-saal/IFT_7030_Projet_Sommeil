"""
Télécharge un SUBSET du dataset DCSM (Danish Center for Sleep Medicine,
255 sujets, voir src/sleep_rem/data/dcsm_loader.py pour le contexte complet)

Pourquoi un sous-ensemble et pas le dataset complet:
L'archive officielle (erda.ku.dk) n'expose qu'un seul fichier zip de **365 Go** pour les 255 sujets,
complètement disproportionné pour notre simple test de généralisation externe (notre propre
jeu ST ne fait que 44 nuits).
Le paquet `psg_utils` des auteurs (dépendance de `u-time`, qui lui dépend de TensorFlow,
est une dépendance qu'on ne veut PAS ajouter juste pour un téléchargement) révèle le vrai mécanisme :
Chaque fichier est aussi accessible individuellement sur un second serveur
(`https://sid.erda.dk/share_redirect/fUH3xbOXv8/`), avec une liste de contrôle
(sommes sha256) côté GitHub (perslev/psg-utils).
Ce script réplique directement cette logique (quelques dizaines de lignes) sans dépendre ni de `u-time` ni de
`psg_utils`.

Chaque sujet pèse environ 1 Go (psg.h5, 256Hz, plusieurs canaux), veuillez prévoir l'espace
disque et le temps de téléchargement en conséquence (N=30 sujets ~= 30 Go).

Reprenable: Un fichier déjà présent ET dont le sha256 est valide n'est pas
retéléchargé (même logique que scripts/preprocess.py::cache_all_records())

Utilisation (depuis la racine du projet, avec le venv actif):
    python scripts/10_fetch_dcsm_subset.py --n-subjects 30
"""

import argparse
import hashlib
import sys
from pathlib import Path

import requests

sys.stdout.reconfigure(encoding="utf-8")

REPO_ROOT = Path(__file__).resolve().parents[1]
CHECKSUMS_PATH = REPO_ROOT / "data" / "metadata" / "dcsm_checksums.txt"
OUT_DIR = REPO_ROOT / "data" / "raw_dcsm"

SERVER_URL = "https://sid.erda.dk/share_redirect/fUH3xbOXv8"


def load_checksums(path: Path) -> list[tuple[str, str]]:
    """
    Lit `dcsm_checksums.txt` (format "sha256 sujet/fichier", une ligne par
    fichier, 2 fichiers par sujet, psg.h5 et hypnogram.ids, copié depuis
    github.com/perslev/psg-utils, voir le docstring du module pour le contexte)
    """
    entries = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            sha256, file_name = line.strip().split(" ", maxsplit=1)
            entries.append((sha256, file_name))
    return entries


def sha256_of(path: Path) -> str:
    file_hash = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            file_hash.update(chunk)
    return file_hash.hexdigest()


def download_and_validate(sha256: str, file_name: str, out_dir: Path) -> None:
    out_path = out_dir / file_name
    if out_path.exists() and sha256_of(out_path) == sha256:
        print(f"  {file_name} : déjà présent, sha256 valide, sauté.")
        return

    out_path.parent.mkdir(parents=True, exist_ok=True)
    url = f"{SERVER_URL}/{file_name}"
    print(f"  {file_name} : téléchargement depuis {url} ...")
    response = requests.get(url, allow_redirects=True, timeout=120)
    if not response.ok:
        raise RuntimeError(f"Échec du téléchargement ({response.status_code}) : {url}")
    out_path.write_bytes(response.content)

    actual_sha256 = sha256_of(out_path)
    if actual_sha256 != sha256:
        out_path.unlink()
        raise RuntimeError(f"Sha256 invalide pour {file_name} (attendu {sha256}, obtenu {actual_sha256}) - relancer le script.")
    print(f"  {file_name} : OK ({len(response.content) / 1e6:.0f} Mo)")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--n-subjects", type=int, default=30, help="Nombre de sujets DCSM à télécharger (défaut : 30)")
    args = parser.parse_args()

    entries = load_checksums(CHECKSUMS_PATH)
    # 2 fichiers par sujet (psg.h5 + hypnogram.ids), voir load_checksums()
    n_files = args.n_subjects * 2
    entries = entries[:n_files]

    print(f"Téléchargement de {args.n_subjects} sujets DCSM ({len(entries)} fichiers) dans {OUT_DIR}")
    for i, (sha256, file_name) in enumerate(entries):
        print(f"[{i + 1}/{len(entries)}]", end=" ")
        download_and_validate(sha256, file_name, OUT_DIR)

    subject_dirs = sorted({p.split("/")[0] for _, p in entries})
    print(f"\n{len(subject_dirs)} sujets disponibles dans {OUT_DIR}")


if __name__ == "__main__":
    main()
