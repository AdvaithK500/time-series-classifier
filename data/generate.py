"""
generate.py — Synthetic Human Activity Recognition dataset

Simulates 6-axis IMU data (accel + gyro) at 50 Hz from an Arduino Nano BLE Sense 33
for 6 activity classes. Signal characteristics match real HAR datasets (UCI, WISDM).

Classes:
    0 — Walking      (periodic ~2 Hz, moderate amplitude)
    1 — Running      (periodic ~3 Hz, high amplitude)
    2 — Cycling      (periodic ~1.5 Hz, smooth)
    3 — Standing     (near-zero motion + low-frequency sway)
    4 — Sitting      (very low motion)
    5 — Stairs       (asymmetric ~1.5 Hz, impulsive)

This generator is intentionally reusable — same interface as loading real UCR data.
"""

import numpy as np
from pathlib import Path

SAMPLE_RATE_HZ = 50
WINDOW_LEN     = 128        # 2.56 s windows (standard HAR benchmark)
N_CHANNELS     = 6          # ax, ay, az, gx, gy, gz
CLASS_NAMES    = ["Walking", "Running", "Cycling", "Standing", "Sitting", "Stairs"]
N_CLASSES      = len(CLASS_NAMES)


def _make_window(cls: int, rng: np.random.Generator) -> np.ndarray:
    """Return one (WINDOW_LEN, N_CHANNELS) window for the given class."""
    t = np.linspace(0, WINDOW_LEN / SAMPLE_RATE_HZ, WINDOW_LEN)
    window = np.zeros((WINDOW_LEN, N_CHANNELS))

    if cls == 0:  # Walking — 2 Hz periodic
        f = rng.uniform(1.8, 2.2)
        ph = rng.uniform(0, 2*np.pi, N_CHANNELS)
        amp = np.array([0.8, 0.4, 9.6, 15, 8, 10])
        for i in range(N_CHANNELS):
            window[:, i] = amp[i] * np.sin(2*np.pi*f*t + ph[i])
        window[:, 2] += 9.81  # gravity on z-accel

    elif cls == 1:  # Running — 3 Hz, high amplitude
        f = rng.uniform(2.7, 3.3)
        ph = rng.uniform(0, 2*np.pi, N_CHANNELS)
        amp = np.array([2.0, 1.2, 3.5, 40, 25, 35])
        for i in range(N_CHANNELS):
            window[:, i] = amp[i] * np.sin(2*np.pi*f*t + ph[i])
            # add harmonic for realistic footstrike shape
            window[:, i] += 0.3*amp[i] * np.sin(4*np.pi*f*t + ph[i])
        window[:, 2] += 9.81

    elif cls == 2:  # Cycling — smooth 1.5 Hz
        f = rng.uniform(1.2, 1.8)
        ph = rng.uniform(0, 2*np.pi, N_CHANNELS)
        amp = np.array([0.5, 1.2, 0.3, 5, 12, 3])
        for i in range(N_CHANNELS):
            window[:, i] = amp[i] * np.sin(2*np.pi*f*t + ph[i])
        window[:, 1] += 9.81 * np.cos(np.pi/6)   # gravity component on y

    elif cls == 3:  # Standing — near-zero + body sway (~0.3 Hz)
        for i in range(N_CHANNELS):
            window[:, i] = 0.05 * np.sin(2*np.pi*0.3*t + rng.uniform(0, 2*np.pi))
        window[:, 2] += 9.81

    elif cls == 4:  # Sitting — very low motion
        for i in range(N_CHANNELS):
            window[:, i] = 0.02 * rng.standard_normal(WINDOW_LEN)
        window[:, 2] += 9.81

    else:  # Stairs — asymmetric impulse ~1.5 Hz
        f = rng.uniform(1.3, 1.7)
        for i in range(N_CHANNELS):
            base = np.sin(2*np.pi*f*t)
            # impulse at each step (asymmetric)
            impulse = np.where(base > 0.8, (base - 0.8)*5, 0)
            window[:, i] = np.array([1.5, 0.6, 2.0, 20, 12, 15])[i] * (base + impulse)
        window[:, 2] += 9.81 * 0.87  # tilted gravity

    # Add sensor noise (Arduino Nano BLE Sense LSM9DS1 specs)
    noise_std = np.array([0.05, 0.05, 0.05, 0.5, 0.5, 0.5])
    window += rng.normal(0, noise_std, window.shape)
    return window.astype(np.float32)


def generate_dataset(n_per_class: int = 300, seed: int = 42):
    """
    Generate (X, y) arrays.
    X shape: (N, N_CHANNELS, WINDOW_LEN)  — channels-first for PyTorch Conv1d
    y shape: (N,)
    """
    rng = np.random.default_rng(seed)
    X, y = [], []
    for cls in range(N_CLASSES):
        for _ in range(n_per_class):
            w = _make_window(cls, rng)
            X.append(w.T)   # (C, T) — channels-first
            y.append(cls)
    X = np.stack(X).astype(np.float32)
    y = np.array(y, dtype=np.int64)

    # Shuffle
    idx = rng.permutation(len(y))
    return X[idx], y[idx]


def train_val_test_split(X, y, val=0.15, test=0.15, seed=42):
    rng = np.random.default_rng(seed)
    n   = len(y)
    idx = rng.permutation(n)
    n_test = int(n * test)
    n_val  = int(n * val)
    i_test = idx[:n_test]
    i_val  = idx[n_test:n_test+n_val]
    i_train= idx[n_test+n_val:]
    return (X[i_train], y[i_train],
            X[i_val],   y[i_val],
            X[i_test],  y[i_test])


if __name__ == "__main__":
    X, y = generate_dataset(n_per_class=300)
    print(f"Generated dataset: X={X.shape}  y={y.shape}")
    print(f"Classes: {CLASS_NAMES}")
    print(f"Samples per class: {[(y==c).sum() for c in range(N_CLASSES)]}")
    out = Path("data")
    out.mkdir(exist_ok=True)
    np.save(out / "X.npy", X)
    np.save(out / "y.npy", y)
    print(f"Saved to data/X.npy, data/y.npy")
