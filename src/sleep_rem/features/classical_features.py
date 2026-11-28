import numpy as np
from scipy import signal
from scipy.integrate import simpson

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
FS_HZ = 100  # Hz, sampling frequency of the raw epoch signal (3000 samples / 30 s)

def welch_band_powers(signal_1d, fs=FS_HZ):
    """Compute Welch PSD and integrate power in delta/theta/alpha/sigma/beta bands."""
    long_fen = min(len(signal_1d), int(2*fs))
    f, Pxx = signal.welch(signal_1d, fs=fs, nperseg=long_fen)

    resolution_freq = f[1] - f[0]
    power = simpson(Pxx, dx=resolution_freq)

    bands = {
        "delta": (0.5, 4),
        "theta": (4, 8),
        "alpha": (8, 12),
        "sigma": (12, 16),
        "beta": (16, 30),
    }

    band_powers = {}

    for band_name, (f_low, f_high) in bands.items():
        band_mask = (f >= f_low) & (f <= f_high)
        band_power = simpson(Pxx[band_mask], dx=resolution_freq)
        band_powers[band_name] = band_power

    return band_powers

def hjorth_params(signal_1d):
    """Compute Hjorth parameters (activity, mobility, complexity) for a 1D signal."""
    
    first_derivative = np.diff(signal_1d)
    second_derivative = np.diff(first_derivative)

    activity = np.var(signal_1d)
    mobility = np.sqrt(np.var(first_derivative) / activity) if activity > 0 else 0
    complexity = (
        np.sqrt(np.var(second_derivative) / np.var(first_derivative)) / mobility
        if mobility > 0 and np.var(first_derivative) > 0
        else 0
    )

    return activity, mobility, complexity

def extract_features(signal, channel_config):
    """Extract classical features from a single epoch (1D per channel).

    Args:
        epoch: np.ndarray of shape (n_channels, n_samples)
        channel_config: str, one of "eog_only", "eeg_only", "eeg_eog"

    Returns:
        np.ndarray of shape (n_features,) containing concatenated features for all
        channels present in the given channel config.
    """
    features = []

    # if channel_config == "eog_only":
    #     channels_to_use = [0]  # EOG channel
    # elif channel_config == "eeg_only":
    #     channels_to_use = [1, 2]  # EEG channels
    # elif channel_config == "eeg_eog":
    #     channels_to_use = [0, 1, 2]  # EOG + EEG channels
    # else:
    #     raise ValueError(f"Unknown channel config: {channel_config}")


    for ch_idx in range(len(signal)):
        signal_1d = signal[ch_idx]

        # Compute Welch band powers
        band_powers = welch_band_powers(signal_1d)
        features.extend(band_powers.values())

        # Compute Hjorth parameters
        activity, mobility, complexity = hjorth_params(signal_1d)
        features.extend([activity, mobility, complexity])

    return np.array(features)



def build_feature_matrix(signals, channel_names):
    """Build feature matrix for a batch of signals.

    Args:
        signals: np.ndarray of shape (batch_size, n_channels, n_samples)
        channel_names: list of str, names of channels in the order they appear in signals 
    
    Returns:
        signal features: np.ndarray of shape (batch_size, n_features) containing extracted features
        """
    feature_list = []
    for signal in signals:
        epoch_features = extract_features(signal, channel_names)
        feature_list.append(epoch_features)

    return np.array(feature_list)
