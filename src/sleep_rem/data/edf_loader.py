"""EDF+PSG + Hypnogram -> 30s epochs aligned to annotations.

TODO (Jalon 1 — smoke test on a single SC record before trusting this for the full dataset):
- load_raw_and_annotations(psg_path, hyp_path): mne.io.read_raw_edf + mne.read_annotations,
  raw.set_annotations(...).
- get_channel_data(raw, channel_names): select + order CHANNEL_NAMES consistently;
  verify exact channel-name strings match across SC and ST files first.
- segment_epochs(raw, annotations): walk the TAL annotation list, emit one epoch of
  EPOCH_LEN samples/channel per 30s-aligned annotation block; skip epochs whose stage
  label isn't in STAGE_TO_BINARY (Movement/unscored).
- trim_wake_buffer(signals, labels, onsets, buffer_min=WAKE_BUFFER_MIN): keep only
  buffer_min minutes of Wake epochs on each side of the first/last non-Wake epoch.
- build_record_arrays(psg_path, hyp_path) -> dict: composes the above into one call,
  always returning all 3 channels (EEG Fpz-Cz, EEG Pz-Oz, EOG horizontal) — channel
  slicing for a given CHANNEL_CONFIGS entry happens later, at cache-read time, not here.
"""