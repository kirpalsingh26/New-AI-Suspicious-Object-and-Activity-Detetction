"""Train the LSTM Autoencoder on NORMAL camera feature sequences.

Input CSV columns (recorded from normal surveillance operation):
  person_count, mean_speed, max_speed, weapon_count, raised_hands_count

Saves:
  - ml/models/anomaly_lstm.pt
  - ml/models/anomaly_scaler.joblib
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import joblib
import numpy as np
import torch
import torch.nn as nn
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "backend"))

from app.vision.anomaly.detector import LSTMAutoencoder  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--csv", required=True, help="CSV of normal camera feature rows")
    parser.add_argument("--seq-len", type=int, default=20)
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--out-model", default="ml/models/anomaly_lstm.pt")
    parser.add_argument("--out-scaler", default="ml/models/anomaly_scaler.joblib")
    args = parser.parse_args()

    data = np.loadtxt(args.csv, delimiter=",", skiprows=1, dtype=np.float32)
    if data.ndim != 2 or data.shape[1] != 5 or len(data) <= args.seq_len:
        raise SystemExit("CSV must have 5 numeric columns and more rows than --seq-len.")

    scaler = StandardScaler()
    scaled = scaler.fit_transform(data).astype(np.float32)
    seqs = np.stack([scaled[i : i + args.seq_len] for i in range(len(scaled) - args.seq_len)])
    x = torch.from_numpy(seqs)

    model = LSTMAutoencoder(input_dim=5, hidden_dim=24)
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    loss_fn = nn.MSELoss()

    model.train()
    for epoch in range(1, args.epochs + 1):
        opt.zero_grad()
        recon = model(x)
        loss = loss_fn(recon, x)
        loss.backward()
        opt.step()
        if epoch % 5 == 0 or epoch == 1:
            print(f"Epoch {epoch:02d}/{args.epochs} | MSE={loss.item():.5f}")

    model.eval()
    with torch.no_grad():
        errs = torch.mean((x - model(x)) ** 2, dim=(1, 2)).numpy()
    error_scale = float(np.percentile(errs, 90)) + 1e-4

    out_m = Path(args.out_model)
    out_m.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"state_dict": model.state_dict(), "input_dim": 5, "hidden_dim": 24, "error_scale": error_scale}, out_m)
    joblib.dump(scaler, args.out_scaler)
    print(f"Saved {out_m} and {args.out_scaler} (error_scale={error_scale:.5f})")


if __name__ == "__main__":
    main()
