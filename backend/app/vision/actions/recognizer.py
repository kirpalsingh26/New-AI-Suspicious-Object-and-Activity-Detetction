from __future__ import annotations

import logging
from typing import Any

from app.core.config import config_manager
from app.vision.base import BaseActionRecognizer
from app.vision.types import ModelHealth, TrackState

logger = logging.getLogger(__name__)


class ActionRecognizer(BaseActionRecognizer):
    """Pluggable video action/violence recognizer.

    Loads a trained PyTorch/TorchScript model from `models.actions.model_path` when available.
    When absent, transparently reports `proxy` status (pose/motion heuristics run in RuleEngine).
    """

    def __init__(self) -> None:
        cfg = config_manager.get("models.actions", {}) or {}
        self.model_path = config_manager.resolve_path(str(cfg.get("model_path", "ml/models/violence_model.pt")))
        self.threshold = float(cfg.get("threshold", 0.65))
        self._model = None
        self._status = "proxy"
        self._details = (
            f"Trained violence clip model missing ({self.model_path.name}). "
            "Using pose/motion window heuristics in RuleEngine; train on RWF-2000/UCF-Crime to upgrade."
        )
        if self.model_path.exists():
            try:
                import torch

                self._model = torch.jit.load(str(self.model_path), map_location="cpu")
                self._model.eval()
                self._status = "ready"
                self._details = f"Loaded trained violence model: {self.model_path.name}"
            except Exception as exc:
                self._status = "error"
                self._details = f"Failed loading violence model: {exc}"
                logger.exception("ActionRecognizer load error")

    def evaluate(self, camera_id: int, tracks: list[TrackState], timestamp: float) -> list[dict[str, Any]]:
        # Heuristic actions (punch, fight, robbery, vandalism, climbing) are evaluated by RuleEngine
        # with full explanations; custom clip classifier plugs in here once trained.
        return []

    def health(self) -> ModelHealth:
        return ModelHealth(
            model_key="actions",
            provider="torchscript_clip" if self._model is not None else "heuristic_pose_window",
            version=self.model_path.stem if self._model is not None else "rule-heuristics",
            file_path=str(self.model_path),
            status=self._status,
            details=self._details,
            metrics={"threshold": self.threshold},
        )
