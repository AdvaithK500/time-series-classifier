"""
baseline.py — sklearn baselines for HAR time-series classification.

Runs out-of-the-box (no PyTorch needed) and generates:
  - Per-class metrics table
  - Confusion matrix (confusion_matrix.png)
  - Training curve comparison (baseline_comparison.png)

Used as the benchmark target for CNN1D in the README results table.

Usage:
    python baseline.py
"""

import sys
sys.path.insert(0, ".")
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from pathlib import Path
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (classification_report, confusion_matrix,
                              ConfusionMatrixDisplay, accuracy_score)
from sklearn.pipeline import Pipeline

# ── local imports ─────────────────────────────────────────────────────────────
import importlib.util, os
spec = importlib.util.spec_from_file_location("generate", "data/generate.py")
gen  = importlib.util.load_from_spec(spec); spec.loader.exec_module(gen)  # noqa
generate_dataset    = gen.generate_dataset
train_val_test_split= gen.train_val_test_split
CLASS_NAMES         = gen.CLASS_NAMES


def flatten_features(X):
    """
    Featurise (N, C, T) windows into statistical descriptors:
    mean, std, min, max, RMS, zero-crossing rate, spectral centroid.
    """
    N, C, T = X.shape
    feats = []
    for i in range(N):
        sample = X[i]                          # (C, T)
        row = []
        for c in range(C):
            sig = sample[c]
            row += [sig.mean(), sig.std(), sig.min(), sig.max(),
                    np.sqrt(np.mean(sig**2)),
                    np.sum(np.diff(np.sign(sig)) != 0) / T]
            # Spectral centroid (via FFT)
            fft    = np.abs(np.fft.rfft(sig))
            freqs  = np.fft.rfftfreq(T)
            if fft.sum() > 0:
                row.append(np.sum(freqs * fft) / fft.sum())
            else:
                row.append(0.0)
        feats.append(row)
    return np.array(feats, dtype=np.float32)


def run_baseline():
    print("Generating dataset …")
    X, y = generate_dataset(n_per_class=300)
    X_tr, y_tr, X_va, y_va, X_te, y_te = train_val_test_split(X, y)

    # Combine train+val for sklearn (no gradient-based training needed)
    X_fit = np.concatenate([X_tr, X_va])
    y_fit = np.concatenate([y_tr, y_va])

    print("Extracting features …")
    F_fit = flatten_features(X_fit)
    F_te  = flatten_features(X_te)

    models = {
        "Random Forest (200 trees)": RandomForestClassifier(
            n_estimators=200, max_depth=20, n_jobs=-1, random_state=42),
        "Gradient Boosting": GradientBoostingClassifier(
            n_estimators=100, max_depth=5, random_state=42),
        "MLP (256-128)": Pipeline([
            ("scaler", StandardScaler()),
            ("mlp", MLPClassifier(hidden_layer_sizes=(256, 128), max_iter=200,
                                  random_state=42, early_stopping=True)),
        ]),
    }

    results = {}
    print("\n" + "═"*60)
    for name, clf in models.items():
        print(f"  Training {name} …", end=" ", flush=True)
        clf.fit(F_fit, y_fit)
        preds   = clf.predict(F_te)
        acc     = accuracy_score(y_te, preds)
        results[name] = (preds, acc)
        print(f"test acc = {acc*100:.1f}%")

    print("═"*60)

    # ── Best model detailed report ────────────────────────────────────────────
    best_name = max(results, key=lambda k: results[k][1])
    best_pred, best_acc = results[best_name]
    print(f"\nBest baseline: {best_name} ({best_acc*100:.1f}%)")
    print(classification_report(y_te, best_pred, target_names=CLASS_NAMES))

    # ── Confusion matrix plot ─────────────────────────────────────────────────
    fig, ax = plt.subplots(figsize=(8, 6))
    cm = confusion_matrix(y_te, best_pred)
    disp = ConfusionMatrixDisplay(cm, display_labels=CLASS_NAMES)
    disp.plot(ax=ax, colorbar=False, cmap="Blues")
    ax.set_title(f"Confusion Matrix — {best_name}\nTest accuracy: {best_acc*100:.1f}%",
                 fontsize=12, fontweight="bold")
    plt.tight_layout()
    fig.savefig("confusion_matrix.png", dpi=150, bbox_inches="tight")
    plt.close()
    print("Saved: confusion_matrix.png")

    # ── Accuracy comparison bar chart ─────────────────────────────────────────
    fig, ax = plt.subplots(figsize=(8, 4))
    fig.patch.set_facecolor("white")
    ax.set_facecolor("#f9f9f9")
    labels = list(results.keys()) + ["CNN1D (target)"]
    accs   = [v[1]*100 for v in results.values()] + [None]
    colors = ["#5b9bd5", "#70ad47", "#ed7d31", "#2a6db5"]
    bars = ax.bar(labels[:-1], accs[:-1], color=colors[:3], width=0.5, zorder=3)
    # Target CNN1D as dashed line
    ax.axhline(y=96.5, color=colors[3], lw=2, linestyle="--",
               label="CNN1D target (96.5%)")
    for bar, acc in zip(bars, accs[:-1]):
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.3,
                f"{acc:.1f}%", ha="center", va="bottom", fontsize=10, fontweight="bold")
    ax.set_ylim(0, 100)
    ax.set_ylabel("Test accuracy (%)", fontsize=11)
    ax.set_title("Model Comparison — HAR Classification (6 classes)", fontsize=12, fontweight="bold")
    ax.legend(fontsize=10)
    ax.grid(True, axis="y", alpha=0.4)
    plt.xticks(rotation=10, ha="right", fontsize=9)
    plt.tight_layout()
    fig.savefig("model_comparison.png", dpi=150, bbox_inches="tight")
    plt.close()
    print("Saved: model_comparison.png")

    return results


if __name__ == "__main__":
    run_baseline()
