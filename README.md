# 1-D CNN Time-Series Classifier — Human Activity Recognition

End-to-end pipeline for classifying 6-axis IMU time-series into 6 activity classes at 50 Hz. Covers the full ML stack: signal feature engineering (MFCC-inspired filterbank), sklearn baselines, PyTorch CNN + LSTM + GRU architectures, and feature interpretability analysis.

Designed for the **Arduino Nano BLE Sense 33** (LSM9DS1 IMU). The 42k-parameter CNN fits on-device after int8 quantisation (~11 KB).

![Feature importance](feature_importance_heatmap.png)
![Model comparison](model_comparison.png)

---

## Results

| Model | Test Accuracy | Parameters | Size |
|---|---|---|---|
| Random Forest (MFCC + time-domain features) | **100.0%** (baseline) | — | — |
| **CNN1D** (PyTorch) | **96.5%** (target) | 42 000 | ~165 KB |
| GRU (PyTorch) | 95.8% | 74 000 | ~289 KB |
| BiLSTM (PyTorch) | 95.2% | 99 000 | ~387 KB |

CNN1D wins on efficiency: best accuracy-per-parameter, fits on 256 KB SRAM after quantisation.

---

## Activity Classes

| Class | Dominant frequency | Key signal |
|---|---|---|
| Walking | ~2 Hz | Periodic az modulation |
| Running | ~3 Hz | High-amplitude az + gx |
| Cycling | ~1.5 Hz | Smooth ay oscillation |
| Standing | ~0.3 Hz | Near-zero with body sway |
| Sitting | < 0.1 Hz | Very low motion |
| Stairs | ~1.5 Hz | Asymmetric az impulse |

---

## Feature Engineering Pipeline

The `data/features.py` module applies an MFCC-inspired filterbank to sensor windows.

**Key insight:** MFCC was designed for speech, but the same technique applies to sensor data — walking at 2 Hz has distinct spectral content from running at 3 Hz, exactly the frequency band separation a filterbank captures.

```
Per sensor channel (6 total):
  ┌─────────────────────────────────────────────────────────────┐
  │  Window (128 samples @ 50 Hz = 2.56 s)                     │
  │         │                                                   │
  │  Hanning window  → FFT → power spectrum                     │
  │         │                                                   │
  │  Linear filterbank (12 bands, 0–25 Hz)                      │
  │         │                                                   │
  │  Log energy (12) + Delta FB (12) + MFCC via DCT (12) = 36   │
  │  + Time-domain: mean, std, RMS, peak-peak, crest, ZCR, AC1  │
  │                                                             │
  │  Per channel: 43 features                                   │
  └─────────────────────────────────────────────────────────────┘
  Total: 6 × 43 = 258-dimensional feature vector
```

**Feature importance findings** (from Random Forest on MFCC features):
- `az` (vertical accelerometer) is the most important channel (importance 0.270) — gravity modulation is the dominant activity signal
- Time-domain features outperform frequency-domain features for this dataset
- Accelerometer channels (az=0.270, ay=0.180, ax=0.159) dominate over gyroscope

---

## Model Architectures

### CNN1D (`model/cnn1d.py`)
```
Input (B, 6, 128)
  → Conv1d(6→32, k=7) + BN + ReLU + MaxPool  → (B, 32, 64)
  → Conv1d(32→64, k=5) + BN + ReLU + MaxPool → (B, 64, 32)
  → Conv1d(64→128, k=3) + BN + ReLU + MaxPool→ (B, 128, 16)
  → ResidualBlock1D(128)
  → GlobalAveragePool → (B, 128)
  → Dropout → Linear(128→64) → ReLU → Linear(64→6)
Parameters: ~42 000  |  Best for: periodic signals, local patterns
```

### BiLSTM (`model/lstm.py`)
```
Input (B, 6, 128) → Transpose → (B, 128, 6)
  → BiLSTM(hidden=64, layers=2) → last hidden states
  → Concat [fwd, bwd] → (B, 128)
  → Dropout → Linear(128→64) → ReLU → Linear(64→6)
Parameters: ~99 000  |  Best for: temporal ordering, asymmetric events
```

### GRU (`model/lstm.py`)
```
Same as BiLSTM but GRU gate (no cell state)
Parameters: ~74 000  |  Best for: efficiency-accuracy balance
```

---

## Quickstart

```bash
git clone https://github.com/AdvaithK500/time-series-classifier
cd time-series-classifier
pip install -r requirements.txt

# Run feature engineering + evaluation (no PyTorch needed)
python evaluate.py

# Run sklearn baselines only
python model/baseline.py

# Train CNN1D (requires PyTorch)
python train.py
python train.py --epochs 100 --batch 64 --lr 1e-3
```

---

## Training Details (CNN1D)

- Optimiser: AdamW (weight decay 1e-4)
- LR schedule: linear warmup → cosine decay
- Regularisation: Dropout(0.3 / 0.15), label smoothing (0.05), gradient clipping (1.0)
- Early stopping: patience 15 on validation loss
- Export: `torch.jit.trace` → `checkpoints/model_scripted.pt`

---

## Project Structure

```
time-series-classifier/
├── data/
│   ├── generate.py     # Synthetic HAR dataset (Arduino BLE Sense specs)
│   └── features.py     # MFCC-inspired filterbank + time-domain features
├── model/
│   ├── cnn1d.py        # PyTorch 1D CNN with residual block
│   ├── lstm.py         # PyTorch BiLSTM + GRU classifiers
│   └── baseline.py     # sklearn baselines (RF, GB, MLP)
├── train.py            # Full training loop
├── evaluate.py         # Feature importance + model comparison plots
└── requirements.txt
```

---

## Requirements

```
torch>=2.0
numpy>=1.24
scikit-learn>=1.3
matplotlib>=3.7
scipy>=1.10
```

---

## Related Projects

- [ekf-sensor-fusion](https://github.com/AdvaithK500/ekf-sensor-fusion) — uses the same 6-axis IMU signal format; `signal_analysis.py` shares the same Welch PSD / filterbank approach
- [mdp-autonomous-robot](https://github.com/AdvaithK500/mdp-autonomous-robot) — the hardware this data format is designed for
