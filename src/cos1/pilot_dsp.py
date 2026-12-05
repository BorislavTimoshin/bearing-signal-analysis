"""Small, offline DSP functions for the Stage V-A pilot (never edit MAT arrays)."""

from fractions import Fraction

import numpy as np
from scipy import signal as sp
from .normalization import apply, fit_individual, mean_square_spectrum
from .resampling import transform
from .spectrum import amplitude_spectrum


def remove_trend(x, kind):
    if kind == "none":
        return np.asarray(x).copy()
    if kind not in {"linear", "constant"}:
        raise ValueError("Unknown trend type")
    return sp.detrend(x, type=kind)


def change_rate(x, fs, target, method):
    if method == "fft":
        return transform(x, fs, target)[0]
    ratio = Fraction(target, fs)
    if method != "poly" or len(x) * ratio.numerator % ratio.denominator:
        raise ValueError("Require explicit method and exact output length")
    return sp.resample_poly(
        x, ratio.numerator, ratio.denominator, window=("kaiser", 5), padtype="constant"
    )


def filter_sections(fs, band, order=5):
    return sp.butter(order, band, btype="bandpass", fs=fs, output="sos")


def bandpass(x, fs, band, order=5):
    return sp.sosfiltfilt(filter_sections(fs, band, order), x, padtype="odd")


def envelope(x, fs):
    env = np.abs(sp.hilbert(x))
    return env, amplitude_spectrum(
        env, fs
    )  # amplitude_spectrum demeans before periodic Hann


def zscore(x):
    p = fit_individual(x, "individual_z")
    return apply(x, p), p


def windows(x, size, overlap):
    if not isinstance(size, int) or size <= 0 or not 0 <= overlap < 1:
        raise ValueError("Invalid segmentation")
    exact = size * (1 - overlap)
    if exact != int(exact):
        raise ValueError("Non-integer hop: specify a compatible overlap")
    hop = int(exact)
    starts = np.arange(0, len(x) - size + 1, hop, dtype=int)
    view = (
        np.lib.stride_tricks.sliding_window_view(x, size)[::hop]
        if len(starts)
        else np.empty((0, size), dtype=np.asarray(x).dtype)
    )
    return starts, view


def band_energy(x, fs, lo, hi, center=False):
    f, p = mean_square_spectrum(x, fs, center=center)
    return float(p[(f >= lo) & (f <= hi)].sum())


def kin(fr, g):
    n, d, D, angle = g
    q = d / D * np.cos(np.deg2rad(angle))
    return {
        "BPFO": fr * n / 2 * (1 - q),
        "BPFI": fr * n / 2 * (1 + q),
        "BSF": fr * D / (2 * d) * (1 - q * q),
        "FTF": fr * (1 - q) / 2,
    }


def peak_near(f, a, freq):
    """Strongest actual local peak in ±1.5 Hz, plus ratio to local median (±6, excluding ±1.5)."""
    peaks = sp.find_peaks(a)[0]
    peaks = peaks[np.abs(f[peaks] - freq) <= 1.5]
    if not len(peaks):
        return np.nan, np.nan, np.nan
    i = peaks[np.argmax(a[peaks])]
    dist = np.abs(f - freq)
    return f[i], a[i], a[i] / max(np.median(a[(dist > 1.5) & (dist <= 6)]), 1e-30)
