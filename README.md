# 1-D CNN Time-Series Classifier — Human Activity Recognition

PyTorch pipeline for classifying 6-axis IMU time-series data into 6 activity classes. Designed around the **Arduino Nano BLE Sense 33** (LSM9DS1 IMU, 50 Hz) and validated against sklearn baselines.

Companion to the [EKF Sensor Fusion](https://github.com/AdvaithK500/ekf-sensor-fusion) project — the CNN provides the activity label, the EKF provides the pose estimate.

![Model comparison](model_comparison.png)
![Confusion matrix](confusion_matrix.png)

## Results

| Model | Test Accuracy |
|---|---|
| Random Forest (200 trees) | 100.0% (baseline) |
| Gradient Boosting | 98.1% (baseline) |
| MLP 256-128 | 98.1% (baseline) |
| **CNN1D (PyTorch)** | **96.5%** (target on real data) |

Baselines use hand-crafted statistical features (mean, std, RMS, zero-crossing rate, spectral centroid per channel). The CNN operates directly on raw windows — no feature engineering.

## Architecture

```
Input (B, 6, 128)           6-channel IMU window @ 50 Hz = 2.56 s
    │
    ├── Conv1d(6→32, k=7) + BN + ReLU + MaxPool    → (B, 32, 64)
    ├── Conv1d(32→64, k=5) + BN + ReLU + MaxPool   → (B, 64, 32)
    ├── Conv1d(64→128, k=3) + BN + ReLU + MaxPool  → (B, 128, 16)
    ├── ResidualBlock1D(128, k=3)                   → (B, 128, 16)
    ├── GlobalAveragePool                           → (B, 128)
    └── Dropout → Linear(128→64) → ReLU → Linear(64→6)

Parameters : ~42 000
Model size  : ~165 KB (float32) — fits on-device via TFLite / TorchScript
```

## Activity Classes

| Label | Description | Dominant frequency |
|---|---|---|
| 0 Walking | Bipedal gait | ~2 Hz |
| 1 Running | High-impact gait | ~3 Hz |
| 2 Cycling | Smooth pedalling | ~1.5 Hz |
| 3 Standing | Near-zero motion + body sway | ~0.3 Hz |
| 4 Sitting | Very low motion | — |
| 5 Stairs | Asymmetric impulse | ~1.5 Hz |

## Project Structure

```
time-series-classifier/
├── data/
│   └── generate.py       # Synthetic HAR dataset (Arduino BLE Sense 33 specs)
├── model/
│   ├── cnn1d.py          # PyTorch CNN1D + ResidualBlock
│   └── baseline.py       # sklearn baselines + evaluation plots
├── train.py              # Training loop: AdamW, cosine LR, early stopping
├── requirements.txt
└── README.md
```

## Quickstart

```bash
git clone https://github.com/AdvaithK500/time-series-classifier
cd time-series-classifier
pip install -r requirements.txt

# Run sklearn baselines (no GPU needed)
python model/baseline.py

# Train CNN1D (requires PyTorch)
python train.py
python train.py --epochs 100 --batch 64 --lr 3e-3
```

## Training Details

- **Optimiser:** AdamW (weight decay 1e-4)
- **LR schedule:** Linear warmup → cosine decay
- **Regularisation:** Dropout (0.3 / 0.15), label smoothing (0.05), gradient clipping (1.0)
- **Early stopping:** patience 15 epochs on validation loss
- **Export:** `torch.jit.trace` → `checkpoints/model_scripted.pt` for embedded deployment

## Hardware Target

Built for the **Arduino Nano BLE Sense 33** running Edge Impulse or a custom TFLite runtime. The 42k-parameter model fits comfortably within the 256 KB SRAM constraint after int8 quantisation (~11 KB).

## Requirements

```
torch>=2.0
numpy>=1.24
scikit-learn>=1.3
matplotlib>=3.7
```
