"""
gan.py — Conditional LSTM-GAN for time-series data augmentation.

Generates synthetic 6-axis IMU windows conditioned on activity class.
Used to augment training data in low-data regimes, improving classifier
performance when labelled sensor data is scarce.

Architecture:
  Generator  : class embedding → LSTM → per-timestep output
  Discriminator: real/fake 1D CNN + class prediction (auxiliary classifier GAN)

Based on: AC-GAN (Odena et al., 2017) adapted for time-series.
Relevant to: Senoko Energy (LSTM/RNN/GAN), Synapxe (synthetic physiological data)

Usage:
    python -m model.gan                       # quick demo
    python -m model.gan --epochs 200 --save   # full training
"""

import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
from pathlib import Path


# ── Constants (match data/generate.py) ───────────────────────────────────────
N_CHANNELS  = 6      # ax, ay, az, gx, gy, gz
SEQ_LEN     = 128    # samples per window
N_CLASSES   = 6      # Walking, Running, Cycling, Standing, Sitting, Stairs
LATENT_DIM  = 64     # noise vector dimension
HIDDEN_DIM  = 128    # LSTM hidden size


# ── Generator ─────────────────────────────────────────────────────────────────

class TimeSeriesGenerator(nn.Module):
    """
    LSTM-based conditional generator.

    Input:  noise (B, LATENT_DIM) + class label (B,)
    Output: synthetic window (B, N_CHANNELS, SEQ_LEN)
    """

    def __init__(self, latent_dim=LATENT_DIM, n_classes=N_CLASSES,
                 n_channels=N_CHANNELS, seq_len=SEQ_LEN, hidden=HIDDEN_DIM):
        super().__init__()
        self.seq_len   = seq_len
        self.n_channels= n_channels
        self.hidden    = hidden

        self.class_embed = nn.Embedding(n_classes, 16)

        self.lstm = nn.LSTM(
            input_size  = latent_dim + 16,
            hidden_size = hidden,
            num_layers  = 2,
            batch_first = True,
        )
        self.out = nn.Sequential(
            nn.Linear(hidden, n_channels),
            nn.Tanh(),   # output in [-1, 1]
        )

    def forward(self, z: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
        B = z.size(0)
        emb  = self.class_embed(labels)                  # (B, 16)
        cond = torch.cat([z, emb], dim=1)                # (B, latent+16)
        cond = cond.unsqueeze(1).expand(-1, self.seq_len, -1)  # (B, T, latent+16)
        out, _ = self.lstm(cond)                         # (B, T, hidden)
        out  = self.out(out)                             # (B, T, C)
        return out.permute(0, 2, 1)                      # (B, C, T)


# ── Discriminator ─────────────────────────────────────────────────────────────

class TimeSeriesDiscriminator(nn.Module):
    """
    1D CNN auxiliary-classifier discriminator.

    Returns:
      validity : (B, 1) — real vs fake
      class_out: (B, N_CLASSES) — class prediction (auxiliary loss)
    """

    def __init__(self, n_channels=N_CHANNELS, seq_len=SEQ_LEN,
                 n_classes=N_CLASSES):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv1d(n_channels, 64, kernel_size=7, padding=3),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Conv1d(64, 128, kernel_size=5, padding=2, stride=2),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Conv1d(128, 256, kernel_size=3, padding=1, stride=2),
            nn.LeakyReLU(0.2, inplace=True),
            nn.AdaptiveAvgPool1d(8),
        )
        self.validity  = nn.Linear(256 * 8, 1)
        self.aux_class = nn.Linear(256 * 8, n_classes)

    def forward(self, x: torch.Tensor):
        feat = self.features(x).flatten(1)
        return self.validity(feat), self.aux_class(feat)


# ── Training loop ─────────────────────────────────────────────────────────────

class TimeGANTrainer:
    """
    AC-GAN training loop for time-series data augmentation.

    Training details:
      - Alternating G / D updates (1:1 ratio)
      - Label smoothing: real=0.9, fake=0.0
      - Adam optimisers (lr=2e-4, betas=(0.5, 0.999))
      - Gradient clipping on G (max norm=1.0)
    """

    def __init__(self, device="cpu"):
        self.device = torch.device(device)
        self.G = TimeSeriesGenerator().to(self.device)
        self.D = TimeSeriesDiscriminator().to(self.device)

        self.opt_G = optim.Adam(self.G.parameters(), lr=2e-4, betas=(0.5, 0.999))
        self.opt_D = optim.Adam(self.D.parameters(), lr=2e-4, betas=(0.5, 0.999))

        self.adv_loss = nn.BCEWithLogitsLoss()
        self.cls_loss = nn.CrossEntropyLoss()

    def train_step(self, real_x: torch.Tensor, real_y: torch.Tensor):
        B = real_x.size(0)
        real_x, real_y = real_x.to(self.device), real_y.to(self.device)

        # ── Discriminator update ──────────────────────────────────────────────
        self.opt_D.zero_grad()

        z     = torch.randn(B, LATENT_DIM, device=self.device)
        fake_y = torch.randint(0, N_CLASSES, (B,), device=self.device)
        fake_x = self.G(z, fake_y).detach()

        v_real, c_real = self.D(real_x)
        v_fake, _      = self.D(fake_x)

        real_label = torch.full((B, 1), 0.9, device=self.device)
        fake_label = torch.zeros(B, 1, device=self.device)

        d_loss = (self.adv_loss(v_real, real_label) +
                  self.adv_loss(v_fake, fake_label) +
                  self.cls_loss(c_real, real_y))
        d_loss.backward()
        self.opt_D.step()

        # ── Generator update ──────────────────────────────────────────────────
        self.opt_G.zero_grad()

        z      = torch.randn(B, LATENT_DIM, device=self.device)
        fake_y = torch.randint(0, N_CLASSES, (B,), device=self.device)
        fake_x = self.G(z, fake_y)

        v_fake, c_fake = self.D(fake_x)
        g_loss = (self.adv_loss(v_fake, real_label) +
                  self.cls_loss(c_fake, fake_y))
        g_loss.backward()
        nn.utils.clip_grad_norm_(self.G.parameters(), 1.0)
        self.opt_G.step()

        return d_loss.item(), g_loss.item()

    def generate(self, n_per_class: int = 100) -> tuple[np.ndarray, np.ndarray]:
        """Generate n_per_class synthetic windows for every class."""
        self.G.eval()
        X_gen, y_gen = [], []
        with torch.no_grad():
            for cls in range(N_CLASSES):
                z     = torch.randn(n_per_class, LATENT_DIM, device=self.device)
                y     = torch.full((n_per_class,), cls, dtype=torch.long,
                                   device=self.device)
                xg    = self.G(z, y).cpu().numpy()
                X_gen.append(xg)
                y_gen.extend([cls] * n_per_class)
        return np.concatenate(X_gen), np.array(y_gen)

    def save(self, path: str = "checkpoints/gan.pt"):
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        torch.save({"G": self.G.state_dict(), "D": self.D.state_dict()}, path)
        print(f"Saved: {path}")

    def load(self, path: str = "checkpoints/gan.pt"):
        ckpt = torch.load(path, map_location=self.device)
        self.G.load_state_dict(ckpt["G"])
        self.D.load_state_dict(ckpt["D"])
        print(f"Loaded: {path}")


# ── Quick demo ────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs",  type=int,  default=5)
    parser.add_argument("--batch",   type=int,  default=32)
    parser.add_argument("--save",    action="store_true")
    args = parser.parse_args()

    # Use real dataset
    import sys, os
    sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))
    from data.generate import generate_dataset, train_val_test_split

    X, y = generate_dataset(n_per_class=200)
    X_tr, y_tr, _, _, _, _ = train_val_test_split(X, y)

    # Normalise to [-1, 1]
    X_tr = (X_tr - X_tr.mean()) / (X_tr.std() + 1e-8)

    trainer = TimeGANTrainer()
    dataset = torch.utils.data.TensorDataset(
        torch.FloatTensor(X_tr), torch.LongTensor(y_tr)
    )
    loader  = torch.utils.data.DataLoader(dataset, batch_size=args.batch, shuffle=True)

    print(f"Training TimeGAN for {args.epochs} epochs on {len(X_tr)} real windows...")
    for epoch in range(args.epochs):
        d_losses, g_losses = [], []
        for xb, yb in loader:
            d, g = trainer.train_step(xb, yb)
            d_losses.append(d); g_losses.append(g)
        print(f"  Epoch {epoch+1}/{args.epochs}  "
              f"D={np.mean(d_losses):.4f}  G={np.mean(g_losses):.4f}")

    X_gen, y_gen = trainer.generate(n_per_class=50)
    print(f"Generated: {X_gen.shape}  — {len(set(y_gen))} classes")

    if args.save:
        trainer.save()
