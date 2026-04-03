from __future__ import annotations

import numpy as np
import pandas as pd


def _zero_crossing_rate(x: np.ndarray) -> float:
    """ 
    Compute the zero-crossing rate of a 1D signal.
    Returns the proportion of adjacent samples that have different signs.
    If the signal has fewer than 2 samples, returns 0.0.
        
    """
    s = np.signbit(x)
    return float(np.mean(s[1:] != s[:-1])) if len(x) > 1 else 0.0


def _spectral_entropy(power: np.ndarray, eps: float = 1e-12) -> float:
    """ 
    Compute the spectral entropy of a power spectrum.
     The power array is normalized to sum to 1, and then the entropy is computed as:
     H = -sum(p * log2(p)) / log2(len(p))
     where p is the normalized power. The result is normalized to [0, 1] by dividing by log2(len(p)).
     If the total power is very small (<= eps), returns 0.0 to avoid division by zero.
     Input: power (np.ndarray): 1D array of power values from the FFT.
     Output: float - spectral entropy value in [0, 1]
     """

    power = np.asarray(power, dtype=np.float64)
    total = power.sum()
    if total <= eps:
        return 0.0
    p = power / total
    p = np.clip(p, eps, None)
    return float(-(p * np.log2(p)).sum() / np.log2(len(p)))


def _dominant_freq_idx(x: np.ndarray) -> float:
    """ 
    Compute the index of the dominant frequency bin in the FFT of the signal.
    The input is a 1D signal. The FFT is computed, and the magnitude spectrum is obtained.
    The DC component (index 0) is ignored. The index of the maximum magnitude bin is returned.
    If the signal has fewer than 2 samples, returns 0.0.
    Input: x (np.ndarray): 1D array of signal values.
    Output: float - index of the dominant frequency bin (0-based, ignoring DC)
    """
    if len(x) < 2:
        return 0.0
    fft = np.fft.rfft(x)
    mag = np.abs(fft)
    if len(mag) <= 1:
        return 0.0
    mag[0] = 0.0  # ignore DC
    return float(np.argmax(mag))


def _channel_features(sig: np.ndarray, prefix: str) -> dict[str, float]:
    """ Compute a set of handcrafted features for a single channel signal.
     Returns a dictionary of feature name to value, with keys prefixed by the given prefix.
     Features include: mean, std, min, max, median, IQR, RMS, energy, MAD, mean absolute diff,
     zero-crossing rate, dominant frequency bin index, and spectral entropy.
     Input: sig (np.ndarray): 1D array of signal values for a single channel.
        prefix (str): string prefix to add to feature names (e.g. "ax" for accelerometer x-axis)
        """
    q25, q75 = np.percentile(sig, [25, 75])
    rms = np.sqrt(np.mean(sig ** 2))
    energy = np.mean(sig ** 2)
    abs_diff = np.mean(np.abs(np.diff(sig))) if len(sig) > 1 else 0.0
    fft = np.fft.rfft(sig)
    power = np.abs(fft) ** 2

    feats = {
        f"{prefix}_mean": float(np.mean(sig)),
        f"{prefix}_std": float(np.std(sig)),
        f"{prefix}_min": float(np.min(sig)),
        f"{prefix}_max": float(np.max(sig)),
        f"{prefix}_median": float(np.median(sig)),
        f"{prefix}_iqr": float(q75 - q25),
        f"{prefix}_rms": float(rms),
        f"{prefix}_energy": float(energy),
        f"{prefix}_mad": float(np.mean(np.abs(sig - np.mean(sig)))),
        f"{prefix}_mean_abs_diff": float(abs_diff),
        f"{prefix}_zcr": float(_zero_crossing_rate(sig)),
        f"{prefix}_dom_freq_bin": float(_dominant_freq_idx(sig)),
        f"{prefix}_spec_entropy": float(_spectral_entropy(power)),
    }
    return feats


def extract_handcrafted_features(X: np.ndarray, sensor_cols: list[str]) -> pd.DataFrame:
    """
    X shape: (N, T, C)
    Returns: DataFrame shape (N, F)
    """
    rows: list[dict[str, float]] = []

    for sample in X:
        feat_row: dict[str, float] = {}
        for i, col in enumerate(sensor_cols):
            sig = sample[:, i].astype(np.float64)
            feat_row.update(_channel_features(sig, col))

        accel = sample[:, :3]
        gyro = sample[:, 3:]
        accel_mag = np.linalg.norm(accel, axis=1)
        gyro_mag = np.linalg.norm(gyro, axis=1)

        feat_row.update(_channel_features(accel_mag, "acc_mag"))
        feat_row.update(_channel_features(gyro_mag, "gyro_mag"))

        feat_row["corr_ax_ay"] = float(np.corrcoef(sample[:, 0], sample[:, 1])[0, 1]) if sample.shape[0] > 1 else 0.0
        feat_row["corr_ax_az"] = float(np.corrcoef(sample[:, 0], sample[:, 2])[0, 1]) if sample.shape[0] > 1 else 0.0
        feat_row["corr_ay_az"] = float(np.corrcoef(sample[:, 1], sample[:, 2])[0, 1]) if sample.shape[0] > 1 else 0.0
        feat_row["corr_gx_gy"] = float(np.corrcoef(sample[:, 3], sample[:, 4])[0, 1]) if sample.shape[0] > 1 else 0.0
        feat_row["corr_gx_gz"] = float(np.corrcoef(sample[:, 3], sample[:, 5])[0, 1]) if sample.shape[0] > 1 else 0.0
        feat_row["corr_gy_gz"] = float(np.corrcoef(sample[:, 4], sample[:, 5])[0, 1]) if sample.shape[0] > 1 else 0.0

        for k, v in list(feat_row.items()):
            if np.isnan(v) or np.isinf(v):
                feat_row[k] = 0.0

        rows.append(feat_row)

    return pd.DataFrame(rows)
