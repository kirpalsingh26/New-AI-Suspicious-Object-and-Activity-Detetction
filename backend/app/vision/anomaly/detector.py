from __future__ import annotations

import logging
from collections import deque

import numpy as np
import torch
import torch.nn as nn

from app.core.config import config_manager
from app.vision.base import BaseAnomalyDetector
from app.vision.types import ModelHealth

logger = logging.getLogger(__name__)


class LSTMAutoencoder(nn.Module):
    """Sequence autoencoder scoring unusual camera-level motion & crowd dynamics."""

    def __init__(self, input_dim: int = 5, hidden_dim: int = 24, num_layers: int = 1) -> None:
        super().__init__()
        self.encoder = nn.LSTM(input_dim, hidden_dim, num_layers=num_layers, batch_first=True)
        self.decoder = nn.LSTM(hidden_dim, input_dim, num_layers=num_layers, batch_first=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        enc_out, _ = self.encoder(x)
        bottleneck = enc_out[:, -1:, :].repeat(1, x.size(1), 1)
        dec_out, _ = self.decoder(bottleneck)
        return dec_out


class AnomalyDetector(BaseAnomalyDetector):
    """LSTM autoencoder anomaly detector with adaptive threshold from operator feedback."""

    def __init__(self) -> None:
        cfg = config_manager.get("models.anomaly", {}) or {}
        self.model_path = config_manager.resolve_path(str(cfg.get("model_path", "ml/models/anomaly_lstm.pt")))
        self.scaler_path = config_manager.resolve_path(str(cfg.get("scaler_path", "ml/models/anomaly_scaler.joblib")))
        self.seq_len = int(cfg.get("sequence_length", 20))
        self.threshold = float(cfg.get("threshold", 0.75))
        self.lr = float(cfg.get("adaptive_learning_rate", 0.02))
        self.min_thresh = float(cfg.get("min_threshold", 0.40))
        self.max_thresh = float(cfg.get("max_threshold", 0.95))

        self._buffers: dict[int, deque[list[float]]] = {}
        self._model: LSTMAutoencoder | None = None
        self._scaler = None
        self._error_scale = 1.0
        self._status = "unavailable"
        self._details = f"Model not trained yet ({self.model_path.name} missing). Run ml/train/train_anomaly_lstm.py on normal footage."
        self._load()

    def _load(self) -> None:
        if not self.model_path.exists():
            return
        try:
            ckpt = torch.load(str(self.model_path), map_location="cpu", weights_only=False)
            input_dim = int(ckpt.get("input_dim", 5))
            hidden_dim = int(ckpt.get("hidden_dim", 24))
            self._error_scale = float(ckpt.get("error_scale", 1.0))
            model = LSTMAutoencoder(input_dim=input_dim, hidden_dim=hidden_dim)
            model.load_state_dict(ckpt["state_dict"])
            model.eval()
            self._model = model
            if self.scaler_path.exists():
                import joblib

                self._scaler = joblib.load(self.scaler_path)
            self._status = "ready"
            self._details = f"Loaded LSTM autoencoder ({self.model_path.name}); adaptive threshold={self.threshold:.2f}"
        except Exception as exc:
            self._model = None
            self._status = "error"
            self._details = f"Failed loading LSTM autoencoder: {exc}"
            logger.exception("AnomalyDetector load error")

    def score(self, camera_id: int, feature_vector: list[float]) -> float | None:
        """Feature vector: [person_count, mean_speed, max_speed, weapon_count, raised_hands_count]."""
        if self._model is None:
            return None
        dq = self._buffers.setdefault(camera_id, deque(maxlen=self.seq_len))
        dq.append(feature_vector)
        if len(dq) < self.seq_len:
            return None

        arr = np.array(dq, dtype=np.float32)
        if self._scaler is not None:
            try:
                arr = self._scaler.transform(arr).astype(np.float32)
            except Exception:
                pass

        with torch.no_grad():
            x = torch.from_numpy(arr).unsqueeze(0)
            recon = self._model(x)
            mse = float(torch.mean((x - recon) ** 2).item())
        # Normalize reconstruction error smoothly into [0, 1]
        norm = mse / max(1e-4, mse + self._error_scale)
        return round(norm, 4)

    def adapt_threshold(self, decision: str) -> float:
        """Adjust anomaly threshold from operator review feedback (false_alarm -> raise, verified -> lower)."""
        if decision == "false_alarm":
            self.threshold = min(self.max_thresh, round(self.threshold + self.lr, 3))
        elif decision == "verified":
            self.threshold = max(self.min_thresh, round(self.threshold - self.lr * 0.5, 3))
        config_manager.update({"models": {"anomaly": {"threshold": self.threshold}}})
        return self.threshold

    def health(self) -> ModelHealth:
        return ModelHealth(
            model_key="anomaly",
            provider="lstm_autoencoder",
            version="lstm-ae-v1" if self._model else "untrained",
            file_path=str(self.model_path),
            status=self._status,
            details=self._details,
            metrics={"threshold": self.threshold, "sequence_length": self.seq_len},
        )
