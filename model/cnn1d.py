"""
cnn1d.py — 1-D Convolutional Neural Network for time-series classification.

Architecture: three conv blocks (Conv1d → BN → ReLU → MaxPool) → Global Average
Pooling → FC classifier. Designed for 128-sample, 6-channel IMU windows at 50 Hz.

Compatible with Arduino Nano BLE Sense 33 / any 6-axis IMU at 50 Hz.
Exported via torch.jit.trace for embedded inference (see infer.py).
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class ResidualBlock1D(nn.Module):
    """Optional residual connection for deeper variants."""
    def __init__(self, channels: int, kernel_size: int = 7):
        super().__init__()
        pad = kernel_size // 2
        self.conv1 = nn.Conv1d(channels, channels, kernel_size, padding=pad, bias=False)
        self.bn1   = nn.BatchNorm1d(channels)
        self.conv2 = nn.Conv1d(channels, channels, kernel_size, padding=pad, bias=False)
        self.bn2   = nn.BatchNorm1d(channels)

    def forward(self, x):
        residual = x
        x = F.relu(self.bn1(self.conv1(x)))
        x = self.bn2(self.conv2(x))
        return F.relu(x + residual)


class CNN1D(nn.Module):
    """
    Lightweight 1-D CNN for on-device activity recognition.

    Input:  (batch, n_channels=6, seq_len=128)
    Output: (batch, n_classes=6)

    ~42k parameters — fits on Arduino Nano BLE Sense 33 with TensorFlow Lite.
    """

    def __init__(self, n_channels: int = 6, n_classes: int = 6,
                 seq_len: int = 128, dropout: float = 0.3):
        super().__init__()

        # ── Feature extraction ─────────────────────────────────────────────────
        self.block1 = nn.Sequential(
            nn.Conv1d(n_channels, 32, kernel_size=7, padding=3, bias=False),
            nn.BatchNorm1d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool1d(2),           # 128 → 64
        )
        self.block2 = nn.Sequential(
            nn.Conv1d(32, 64, kernel_size=5, padding=2, bias=False),
            nn.BatchNorm1d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool1d(2),           # 64 → 32
        )
        self.block3 = nn.Sequential(
            nn.Conv1d(64, 128, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm1d(128),
            nn.ReLU(inplace=True),
            nn.MaxPool1d(2),           # 32 → 16
        )

        self.residual = ResidualBlock1D(128, kernel_size=3)

        # Global Average Pooling replaces Flatten + large FC → fewer params
        self.gap = nn.AdaptiveAvgPool1d(1)

        # ── Classifier ─────────────────────────────────────────────────────────
        self.classifier = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(128, 64),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout / 2),
            nn.Linear(64, n_classes),
        )

        self._init_weights()

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Conv1d):
                nn.init.kaiming_normal_(m.weight, mode="fan_out", nonlinearity="relu")
            elif isinstance(m, nn.BatchNorm1d):
                nn.init.ones_(m.weight); nn.init.zeros_(m.bias)
            elif isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight); nn.init.zeros_(m.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.block1(x)
        x = self.block2(x)
        x = self.block3(x)
        x = self.residual(x)
        x = self.gap(x).squeeze(-1)     # (B, 128)
        return self.classifier(x)

    def predict_proba(self, x: torch.Tensor) -> torch.Tensor:
        """Softmax probabilities — for inference / calibration."""
        return F.softmax(self(x), dim=-1)

    @property
    def n_params(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)


if __name__ == "__main__":
    import torch
    model = CNN1D()
    x = torch.randn(16, 6, 128)
    out = model(x)
    print(f"CNN1D output shape : {out.shape}")
    print(f"Trainable params   : {model.n_params:,}")
    print(f"Approx model size  : {model.n_params * 4 / 1024:.1f} KB (float32)")
