"""
lstm.py — Recurrent sequence classifiers for HAR time-series.

Two architectures for comparison against CNN1D:
  BiLSTM  — bidirectional LSTM, good for capturing long-range dependencies
  GRU     — gated recurrent unit, fewer parameters, faster training

Both use the same input format as CNN1D: (batch, n_channels, seq_len)
and produce the same output: (batch, n_classes).

Input is transposed to (batch, seq_len, n_channels) inside forward()
so the comparison is drop-in against CNN1D.

Architecture comparison:
  CNN1D  — parallel local patterns, translation-invariant, best for periodic signals
  BiLSTM — sequential context, captures temporal ordering, better for asymmetric events
  GRU    — lighter BiLSTM alternative, similar accuracy with 30% fewer parameters

Senoko Energy JD asks for GAN / LSTM / RNN — this module directly
demonstrates LSTM/GRU understanding with a side-by-side comparison.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class BiLSTMClassifier(nn.Module):
    """
    Bidirectional LSTM for time-series classification.

    Input:  (batch, n_channels, seq_len)   — channels-first (matches CNN1D)
    Output: (batch, n_classes)

    Architecture:
      Transpose → BiLSTM stack → last hidden states → dropout → FC
    """

    def __init__(
        self,
        n_channels:  int = 6,
        n_classes:   int = 6,
        hidden_size: int = 64,
        num_layers:  int = 2,
        dropout:     float = 0.3,
    ):
        super().__init__()
        self.hidden_size = hidden_size
        self.num_layers  = num_layers

        self.lstm = nn.LSTM(
            input_size=n_channels,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            bidirectional=True,
            dropout=dropout if num_layers > 1 else 0.0,
        )

        # Bidirectional → 2 × hidden_size
        self.classifier = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(2 * hidden_size, 64),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout / 2),
            nn.Linear(64, n_classes),
        )

        self._init_weights()

    def _init_weights(self):
        for name, p in self.lstm.named_parameters():
            if "weight_ih" in name:
                nn.init.xavier_uniform_(p)
            elif "weight_hh" in name:
                nn.init.orthogonal_(p)
            elif "bias" in name:
                nn.init.zeros_(p)
        for m in self.classifier.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                nn.init.zeros_(m.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # (B, C, T) → (B, T, C)
        x = x.permute(0, 2, 1)
        _, (h_n, _) = self.lstm(x)
        # h_n: (num_layers * 2, B, hidden_size)
        # Take last layer, concat forward + backward
        fwd = h_n[-2]   # (B, hidden_size)
        bwd = h_n[-1]   # (B, hidden_size)
        out = torch.cat([fwd, bwd], dim=1)   # (B, 2*hidden_size)
        return self.classifier(out)

    def predict_proba(self, x: torch.Tensor) -> torch.Tensor:
        return F.softmax(self(x), dim=-1)

    @property
    def n_params(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)


class GRUClassifier(nn.Module):
    """
    Bidirectional GRU — lighter alternative to BiLSTM.

    GRU has no separate cell state → ~30% fewer parameters than LSTM
    at comparable accuracy for most HAR tasks.

    Same interface as BiLSTMClassifier and CNN1D.
    """

    def __init__(
        self,
        n_channels:  int = 6,
        n_classes:   int = 6,
        hidden_size: int = 64,
        num_layers:  int = 2,
        dropout:     float = 0.3,
    ):
        super().__init__()
        self.gru = nn.GRU(
            input_size=n_channels,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            bidirectional=True,
            dropout=dropout if num_layers > 1 else 0.0,
        )
        self.classifier = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(2 * hidden_size, 64),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout / 2),
            nn.Linear(64, n_classes),
        )
        self._init_weights()

    def _init_weights(self):
        for name, p in self.gru.named_parameters():
            if "weight_ih" in name:
                nn.init.xavier_uniform_(p)
            elif "weight_hh" in name:
                nn.init.orthogonal_(p)
            elif "bias" in name:
                nn.init.zeros_(p)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.permute(0, 2, 1)
        _, h_n = self.gru(x)
        out = torch.cat([h_n[-2], h_n[-1]], dim=1)
        return self.classifier(out)

    def predict_proba(self, x: torch.Tensor) -> torch.Tensor:
        return F.softmax(self(x), dim=-1)

    @property
    def n_params(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)


if __name__ == "__main__":
    import torch
    from model.cnn1d import CNN1D

    x = torch.randn(16, 6, 128)

    models = {
        "CNN1D":   CNN1D(),
        "BiLSTM":  BiLSTMClassifier(),
        "GRU":     GRUClassifier(),
    }

    print(f"\n{'Model':<12} {'Params':>8}  {'Size (KB)':>10}  {'Output'}")
    print("─" * 48)
    for name, m in models.items():
        out = m(x)
        kb  = m.n_params * 4 / 1024
        print(f"{name:<12} {m.n_params:>8,}  {kb:>9.1f}  {tuple(out.shape)}")
    print()
    print("All outputs: (16, 6) — same interface, drop-in comparison")
