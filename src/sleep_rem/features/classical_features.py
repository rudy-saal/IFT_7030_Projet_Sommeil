"""Hand-crafted per-epoch features: Welch PSD band powers + Hjorth parameters.

TODO (Jalon 3 — Personne A):
- welch_band_powers(signal_1d, fs=FS_HZ) -> dict: scipy.signal.welch, integrate power
  in delta/theta/alpha/sigma/beta bands.
- hjorth_params(signal_1d) -> (activity, mobility, complexity): ~10 lines of numpy,
  no external dependency needed.
- extract_features(epoch, channel_config) -> np.ndarray: loop over whichever channels
  are present for the given channel config and concatenate; feature dimensionality
  naturally varies with channel config (no special-casing needed).
"""
