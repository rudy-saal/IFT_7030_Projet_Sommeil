"""Shared constants for the sleep REM detection pipeline. See doc/ARCHITECTURE.md."""

FS_HZ = 100
EPOCH_SEC = 30
EPOCH_LEN = FS_HZ * EPOCH_SEC  # 3000 samples/epoch

CHANNEL_NAMES = ["EEG Fpz-Cz", "EEG Pz-Oz", "EOG horizontal"]

# TODO (Jalon 1): confirm exact MNE channel-name strings match across SC and ST
# records (whitespace/case may differ) before relying on this list for selection.
CHANNEL_CONFIGS = {
    "eeg_only": [0, 1],
    "eog_only": [2],
    "eeg_eog": [0, 1, 2],
}

# 5-class R&K stage -> binary REM/non-REM label
STAGE_TO_BINARY = {
    "Sleep stage W": 0,
    "Sleep stage 1": 0,
    "Sleep stage 2": 0,
    "Sleep stage 3": 0,
    "Sleep stage 4": 0,
    "Sleep stage R": 1,
    # "Sleep stage ?" / "Movement time" are dropped, not mapped (see epoching.py TODO)
}

WAKE_BUFFER_MIN = 30  # trim to this much Wake before/after the sleep period
SEED = 42