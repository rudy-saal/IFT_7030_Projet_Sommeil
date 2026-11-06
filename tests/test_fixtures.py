"""Sanity checks for the fixtures defined in conftest.py.

These tests don't test any of OUR pipeline logic yet - they just make sure the
fixtures themselves behave correctly: that they find the dataset when it's really
there. (We separately verified, by hand, that they skip cleanly - without errors -
when the dataset or configs/paths.local.yaml is missing; see the PR/commit notes.)

Each test function below receives a fixture simply by naming it as a parameter
(e.g. `dataset_root: Path`) - pytest looks up the matching fixture from conftest.py
and runs it before the test body, automatically.
"""

from pathlib import Path


def test_dataset_root_resolves(dataset_root: Path) -> None:
    """The dataset_root fixture should return a real, existing folder path."""
    assert dataset_root.exists()


def test_sc_sample_files_exist(sc_sample: dict) -> None:
    """Both files of our Sleep Cassette reference sample should exist on disk."""
    assert sc_sample["psg_path"].exists()
    assert sc_sample["hyp_path"].exists()


def test_st_sample_files_exist(st_sample: dict) -> None:
    """Both files of our Sleep Telemetry reference sample should exist on disk."""
    assert st_sample["psg_path"].exists()
    assert st_sample["hyp_path"].exists()