"""
features.py — MFCC-inspired feature extraction for 6-axis IMU windows.

Applies mel-filterbank-style frequency analysis to accelerometer and
gyroscope signals. Originally developed for audio, the MFCC pipeline
transfers directly to sensor data because both share the same structure:
a fixed-rate discrete signal with energy distributed across frequency bands.

Key insight: walking at 2 Hz has distinct spectral content from running at
3 Hz — exactly the frequency band separation MFCC was designed to capture.
The mel scaling (non-linear frequency axis) is *less* important here than
in speech, so we use a linear filterbank as the primary variant, with mel
scaling as a comparison.

Also includes a full set of time-domain and frequency-domain features
compatible with the sklearn baseline pipeline.

Relevance:
  Atomionics — "signal processing basics: Fourier transform, windowing,
                filtering" (direct JD match)
  Synapxe    — "feature engineering: engineer time-domain and
                frequency-domain features from physiological data"
"""

from __future__ import annotations
import numpy as np
from scipy import signal as sp_signal
from dataclasses import dataclass


# ── Filterbank settings ───────────────────────────────────────────────────────

SAMPLE_RATE_HZ = 50      # Arduino Nano BLE Sense 33 IMU @ 50 Hz
N_FILTERS      = 12      # number of filterbank channels
N_CEPSTRAL     = 12      # number of cepstral coefficients (DCT outputs)
WINDOW_LEN     = 128     # samples per window (2.56 s)


def _hz_to_mel(hz: float) -> float:
    return 2595.0 * np.log10(1.0 + hz / 700.0)


def _mel_to_hz(mel: float) -> float:
    return 700.0 * (10.0 ** (mel / 2595.0) - 1.0)


def make_filterbank(
    n_filters: int = N_FILTERS,
    n_fft:     int = WINDOW_LEN,
    fs:        float = SAMPLE_RATE_HZ,
    mel_scale: bool = False,
) -> np.ndarray:
    """
    Build a triangular filterbank matrix.

    mel_scale=False : linear frequency spacing (better for sensor data)
    mel_scale=True  : mel frequency spacing (better for speech)

    Returns shape: (n_filters, n_fft // 2 + 1)
    """
    n_bins  = n_fft // 2 + 1
    freqs   = np.linspace(0, fs / 2, n_bins)

    if mel_scale:
        low  = _hz_to_mel(0)
        high = _hz_to_mel(fs / 2)
        points_mel = np.linspace(low, high, n_filters + 2)
        points_hz  = np.array([_mel_to_hz(m) for m in points_mel])
    else:
        points_hz = np.linspace(0, fs / 2, n_filters + 2)

    fbank = np.zeros((n_filters, n_bins))
    for i in range(n_filters):
        lo, centre, hi = points_hz[i], points_hz[i+1], points_hz[i+2]
        for j, f in enumerate(freqs):
            if lo <= f <= centre:
                fbank[i, j] = (f - lo) / (centre - lo + 1e-9)
            elif centre < f <= hi:
                fbank[i, j] = (hi - f) / (hi - centre + 1e-9)
    return fbank


# Precompute the filterbank (reused across all calls)
_LINEAR_FBANK = make_filterbank(mel_scale=False)
_MEL_FBANK    = make_filterbank(mel_scale=True)


def extract_filterbank_features(
    window:    np.ndarray,
    mel_scale: bool = False,
    delta:     bool = True,
) -> np.ndarray:
    """
    Extract filterbank energy features from one sensor window.

    Parameters
    ----------
    window    : (N_CHANNELS, WINDOW_LEN) — channels-first
    mel_scale : use mel filterbank instead of linear
    delta     : append delta (first derivative) features

    Returns
    -------
    features : 1-D array of length:
        n_channels × n_filters          (no delta)
        n_channels × n_filters × 2      (with delta)
    """
    C, T   = window.shape
    fbank  = _MEL_FBANK if mel_scale else _LINEAR_FBANK
    feats  = []

    for c in range(C):
        sig     = window[c] * np.hanning(T)   # Hanning window before FFT
        spectrum= np.abs(np.fft.rfft(sig, n=WINDOW_LEN)) ** 2
        energies= fbank @ spectrum             # (n_filters,)
        log_e   = np.log(energies + 1e-9)     # log-energy (dB-like)
        feats.append(log_e)

        if delta:
            # First-order delta: captures rate-of-change across the filterbank
            d = np.gradient(log_e)
            feats.append(d)

    return np.concatenate(feats)


def extract_mfcc(
    window:       np.ndarray,
    n_cepstral:   int = N_CEPSTRAL,
) -> np.ndarray:
    """
    Extract MFCC coefficients (linear filterbank + DCT).

    MFCCs decorrelate the filterbank channels via the DCT,
    which can improve classifier performance on correlated features.

    Returns: (n_channels × n_cepstral,) feature vector
    """
    from scipy.fft import dct
    C, T  = window.shape
    feats = []

    for c in range(C):
        sig      = window[c] * np.hanning(T)
        spectrum = np.abs(np.fft.rfft(sig, n=WINDOW_LEN)) ** 2
        log_e    = np.log(_LINEAR_FBANK @ spectrum + 1e-9)
        cepstra  = dct(log_e, type=2, norm="ortho")[:n_cepstral]
        feats.append(cepstra)

    return np.concatenate(feats)


def extract_all_features(window: np.ndarray) -> np.ndarray:
    """
    Full feature vector combining time-domain + filterbank + MFCC.

    Breakdown (per channel):
      Time domain  : mean, std, rms, peak-peak, crest factor, ZCR, autocorr(1)  → 7
      Filterbank   : 12 log-energies + 12 deltas                                → 24
      MFCC         : 12 cepstral coefficients                                   → 12
      ──────────────────────────────────────────────────────────────────────────
      Per channel  : 43 features
      Total (×6)   : 258 features
    """
    feats = []
    C, T  = window.shape

    for c in range(C):
        sig = window[c]

        # ── Time domain ──────────────────────────────────────────────────
        mean     = float(np.mean(sig))
        std      = float(np.std(sig))  + 1e-9
        rms      = float(np.sqrt(np.mean(sig**2)))
        pp       = float(sig.max() - sig.min())
        crest    = rms / std
        zcr      = float(np.sum(np.diff(np.sign(sig - mean)) != 0)) / T
        ac1      = float(np.corrcoef(sig[:-1], sig[1:])[0, 1]) if T > 1 else 0.0
        td       = [mean, std, rms, pp, crest, zcr, ac1]

        # ── Filterbank energies + deltas ─────────────────────────────────
        spec     = np.abs(np.fft.rfft(sig * np.hanning(T), n=WINDOW_LEN))**2
        log_e    = np.log(_LINEAR_FBANK @ spec + 1e-9)
        delta    = np.gradient(log_e)
        fb       = np.concatenate([log_e, delta])

        # ── MFCC ─────────────────────────────────────────────────────────
        from scipy.fft import dct
        mfcc     = dct(log_e, type=2, norm="ortho")[:N_CEPSTRAL]

        feats.append(np.concatenate([td, fb, mfcc]))

    return np.array(feats).ravel().astype(np.float32)


@dataclass
class FeatureNames:
    """Human-readable names for the feature vector — for importance plots."""
    time_domain = ["mean", "std", "rms", "peak-peak", "crest", "ZCR", "AC1"]
    filterbank  = [f"FB{i}" for i in range(N_FILTERS)]
    delta_fb    = [f"ΔFB{i}" for i in range(N_FILTERS)]
    mfcc        = [f"MFCC{i}" for i in range(N_CEPSTRAL)]
    per_channel = time_domain + filterbank + delta_fb + mfcc  # 43 features

    @classmethod
    def all_names(cls, channels: list[str]) -> list[str]:
        return [f"{ch}_{f}" for ch in channels for f in cls.per_channel]
