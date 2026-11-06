"""Pytest fixtures shared across the test suite.

Why this file exists: several of our tests need to open real EDF files from the
Sleep-EDF Expanded dataset. That dataset is ~8.2 GB and lives OUTSIDE this git repo
(see .gitignore) at a path that is different on every team member's computer. That
local path is stored in configs/paths.local.yaml, which is also gitignored (so each
person keeps their own copy, see configs/paths.example.yaml for the template).

Because of that, a teammate who just cloned the repo and hasn't set up
configs/paths.local.yaml yet (or hasn't downloaded the dataset yet) should NOT see
a confusing test failure. Instead, any test that needs the real dataset should be
SKIPPED with a clear message explaining what's missing. That's exactly what the
fixtures below do: they raise `pytest.skip(...)` instead of an error whenever the
dataset isn't available on the current machine.

Pytest automatically makes every fixture defined in this file available to any test
function in the tests/ folder, just by naming it as a parameter (no import needed).
"""

from pathlib import Path

import pytest
import yaml


@pytest.fixture
def dataset_root() -> Path:
    """Return the local folder that contains the extracted Sleep-EDF Expanded dataset.

    This reads configs/paths.local.yaml, which looks like:
        dataset_root: "C:\\...\\sleep-edf-database-expanded-1.0.0\\..."

    If that file doesn't exist, or the path it points to doesn't exist on this
    machine, we skip the test instead of failing it - the test isn't broken, the
    local environment just isn't fully set up yet.
    """
    # Path(__file__) = this conftest.py file. .resolve() makes it an absolute path.
    # .parents[1] walks up two levels: tests/conftest.py -> tests/ -> repo root.
    # From there we go back down into configs/paths.local.yaml.
    paths_file = Path(__file__).resolve().parents[1] / "configs" / "paths.local.yaml"

    if not paths_file.exists():
        pytest.skip(
            f"{paths_file} not found. "
            "Copy configs/paths.example.yaml to configs/paths.local.yaml and set "
            "dataset_root to point at your own local copy of the dataset."
        )

    # yaml.safe_load turns the YAML file's content into a Python dict,
    # e.g. {"dataset_root": "C:\\...\\sleep-edf-database-expanded-1.0.0\\..."}
    with open(paths_file, encoding="utf-8") as f:
        config = yaml.safe_load(f)

    root = Path(config["dataset_root"])
    if not root.exists():
        pytest.skip(f"dataset_root '{root}' (from configs/paths.local.yaml) does not exist on this machine.")

    return root


@pytest.fixture
def sc_sample(dataset_root: Path) -> dict:
    """Return the file paths for ONE Sleep Cassette (SC) night used as our reference sample.

    We picked subject 4001, night 0 (filename "SC4001E0") as the one record we keep
    reusing throughout Jalon 1 while we build and test the EDF-parsing code, instead
    of testing on a different random file every time. This fixture itself depends on
    (uses) the `dataset_root` fixture above - pytest resolves that chain automatically.

    Note: the Hypnogram (annotations) file does NOT share the exact same filename as
    the PSG (signal) file - the scorer-letter suffix differs ("E0" for the PSG vs
    "EC" for this particular Hypnogram). That's a real quirk of this dataset, not a
    bug in our code - see find_hypnogram_path() in edf_loader.py (added in a later
    step) for the general-purpose way we handle this for every record.
    """
    psg_path = dataset_root / "sleep-cassette" / "SC4001E0-PSG.edf"
    hyp_path = dataset_root / "sleep-cassette" / "SC4001EC-Hypnogram.edf"

    if not (psg_path.exists() and hyp_path.exists()):
        pytest.skip(f"SC sample files not found: {psg_path} / {hyp_path}")

    return {"psg_path": psg_path, "hyp_path": hyp_path}


@pytest.fixture
def st_sample(dataset_root: Path) -> dict:
    """Return the file paths for ONE Sleep Telemetry (ST) night used as our reference sample.

    We use this second sample, from the OTHER dataset subset (Sleep Telemetry instead
    of Sleep Cassette), specifically to double-check that assumptions we make about
    channel names / annotation format from the SC sample above also hold for ST -
    the two subsets were recorded under different study protocols, so they are not
    guaranteed to be identical in every detail.
    """
    psg_path = dataset_root / "sleep-telemetry" / "ST7011J0-PSG.edf"
    hyp_path = dataset_root / "sleep-telemetry" / "ST7011JP-Hypnogram.edf"

    if not (psg_path.exists() and hyp_path.exists()):
        pytest.skip(f"ST sample files not found: {psg_path} / {hyp_path}")

    return {"psg_path": psg_path, "hyp_path": hyp_path}