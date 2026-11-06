"""Shared constants for the sleep REM detection pipeline. See doc/ARCHITECTURE.md.
"""

# --- Signal format -----------------------------------------------------------
# All PSG recordings in Sleep-EDF Expanded sample the channels we care about
# (EEG/EOG) at 100 Hz. Confirmed on real files in Jalon 1 (scripts/01_inspect_edf_sample.py):
# both the SC and ST subsets use this same rate for these channels
FS_HZ = 100

# Sleep stages are scored by human experts in fixed 30-second windows - this is a
# clinical convention (AASM/R&K scoring rules), not something we chose ourselves.
EPOCH_SEC = 30

# Number of raw signal samples in one 30-second epoch, at 100 Hz: 100 * 30 = 3000.
# This is the length of the 1D vector our models will actually see per channel.
EPOCH_LEN = FS_HZ * EPOCH_SEC  # 3000 samples/epoch

# --- Channels ------------------------------------------------------------------
# The exact channel-name strings as they appear inside the EDF files themselves
# (mne reads them from the file's own header - we don't invent these strings).
#
# Jalon 1 finding (2026-11-06, scripts/01_inspect_edf_sample.py): these 3 exact
# strings are IDENTICAL between the SC (Sleep Cassette) and ST (Sleep Telemetry)
# subsets, no whitespace/casing mismatch, so no normalization is needed when
# selecting channels later in get_channel_data(). (SC files additionally contain
# "Resp oro-nasal", "EMG submental", "Temp rectal", "Event marker"; ST files
# additionally contain "EMG submental" and "Marker" - we simply don't ask for
# those extra channels, since our project only uses EEG + EOG.)
CHANNEL_NAMES = ["EEG Fpz-Cz", "EEG Pz-Oz", "EOG horizontal"]

# Which of the 3 channels above to keep, for each of our 3 experimental conditions
# (see doc/ARCHITECTURE.md section 1 - "comparaison de canaux"). The numbers are
# just indices into CHANNEL_NAMES: 0="EEG Fpz-Cz", 1="EEG Pz-Oz", 2="EOG horizontal".
CHANNEL_CONFIGS = {
    "eeg_only": [0, 1],
    "eog_only": [2],
    "eeg_eog": [0, 1, 2],
}

# --- Labels ----------------------------------------------------------------
# Sleep-EDF hypnogram files label every annotated segment with one of these exact
# strings (confirmed on real SC/ST files in Jalon 1). Our project simplifies the
# usual 5-stage sleep scoring problem into a binary one: REM (1) vs. everything
# else (0) - see doc/ARCHITECTURE.md section 1 for why we made that choice.
STAGE_TO_BINARY = {
    "Sleep stage W": 0,   # Wake
    "Sleep stage 1": 0,   # N1 (light sleep)
    "Sleep stage 2": 0,   # N2
    "Sleep stage 3": 0,   # N3 (deep sleep)
    "Sleep stage 4": 0,   # N4 (deep sleep, older R&K scoring - AASM merges this into N3)
    "Sleep stage R": 1,   # REM - the stage our whole project is built around
    # "Sleep stage ?" (unscored/movement) is intentionally NOT listed here: any
    # epoch with this label, or any other string not in this dict, gets DROPPED
    # entirely rather than guessed at, see segment_epochs() in edf_loader.py.

    # Jalon 1 finding: some SC hypnogram files pad their very last block with
    # "Sleep stage ?" running past the end of the actual recorded signal, which is
    # exactly the kind of junk data this exclusion rule is meant to filter out
}

# How many minutes of Wake to keep on either side of the sleep period, when
# trimming a night's epochs (long Wake stretches before/after sleep would
# otherwise dominate the dataset and make the REM-vs-non-REM class imbalance
# even worse than it already is). See trim_wake_buffer() in edf_loader.py.
WAKE_BUFFER_MIN = 30

# Fixed random seed, reused everywhere we need reproducible randomness
SEED = 42