"""Jalon 0 — inspect SC-subjects.xls / ST-subjects.xls before writing composition.py.

Blocking first step: confirms exact column names (especially which ST column encodes
night-to-condition mapping) so src/sleep_rem/data/composition.py's join logic is
written against real columns, not guesses. See doc/ARCHITECTURE.md section 2.

Usage (from repo root, with the venv active):
    python scripts/00_inspect_subject_xls.py
"""

from pathlib import Path

import pandas as pd
import yaml


def load_dataset_root() -> Path:
    paths_file = Path(__file__).resolve().parents[1] / "configs" / "paths.local.yaml"
    if not paths_file.exists():
        raise FileNotFoundError(
            f"{paths_file} not found. Fix: Copy configs/paths.example.yaml to "
            "configs/paths.local.yaml and point it at your local dataset copy."
        )
    with open(paths_file, encoding="utf-8") as f:
        config = yaml.safe_load(f)
    return Path(config["dataset_root"])


def inspect_xls(path: Path) -> None:
    print(f"\n=== {path.name} ===")
    if not path.exists():
        print(f"  NOT FOUND at {path}")
        return
    df = pd.read_excel(path, engine="xlrd")
    print(f"shape: {df.shape}")
    print(f"columns: {list(df.columns)}")
    print("dtypes:")
    print(df.dtypes)
    print("head:")
    print(df.head(10))


def main() -> None:
    dataset_root = load_dataset_root()
    inspect_xls(dataset_root / "SC-subjects.xls")
    inspect_xls(dataset_root / "ST-subjects.xls")


if __name__ == "__main__":
    main()