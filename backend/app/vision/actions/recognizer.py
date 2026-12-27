from __future__ import annotations

import logging
from collections import deque
from typing import Any

import numpy as np
import torch
import torch.nn as nn

from app.core.config import config_manager
from app.vision.base import BaseActionRecognizer
from app.vision.types import ModelHealth, TrackState, WeaponCandidate

logger = logging.getLogger(__name__)

ACTION_CLASSES = [
    "normal",
    "punching",
    "slapping",
    "kicking",
    "stabbing",
    "shooting_pose",
]

# Per-frame feature dimension: 17 COCO keypoints * 2 (normalized x,y relative to bbox) + 3 weapon flags (firearm, sharp, blunt)
FEATURE_DIM = 17 * 2 + 3


class PoseWeaponGRU(nn.Module):
    """Lightweight sequence classifier combining normalized pose trajectories and weapon context."""

    def __init__(self, input_dim: int = FEATURE_DIM, hidden_dim: int = 48, num_classes: int = len(ACTION_CLASSES)) -> None:
        super().__init__()
        self.gru = nn.GRU(input_dim, hidden_dim, num_layers=1, batch_first=True)
        self.head = nn.Sequential(
            nn.LayerNorm(hidden_dim),
            nn.Dropout(0.2),
            nn.Linear(hidden_dim, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out, _ = self.gru(x)
        return self.head(out[:, -1, :])


def extract_pose_weapon_features(track: TrackState, weapons: list[WeaponCandidate]) -> list[float]:
    """Encode a tracked person's pose relative to their bbox plus linked weapon flags."""
    x1, y1, x2, y2 = track.bbox
    bw = max(1.0, x2 - x1)
    bh = max(1.0, y2 - y1)
    feats: list[float] = []
    if track.pose and len(track.pose.keypoints) >= 17:
        for kx, ky, kc in track.pose.keypoints[:17]:
            if kc > 0.2:
                feats.extend([(kx - x1) / bw, (ky - y1) / bh])
            else:
                feats.extend([0.0, 0.0])
    else:
        feats.extend([0.0] * 34)

    linked = [w for w in weapons if w.linked_track_id == track.track_id]
    has_firearm = 1.0 if any(w.group_type == "firearm" for w in linked) else 0.0
    has_sharp = 1.0 if any(w.group_type == "sharp" for w in linked) else 0.0
    has_blunt = 1.0 if any(w.group_type == "blunt" for w in linked) else 0.0
    feats.extend([has_firearm, has_sharp, has_blunt])
    return feats


class ActionRecognizer(BaseActionRecognizer):
    """Separate pose+weapon sequence action model (6 classes).

    Classes: normal, punching, slapping, kicking, stabbing, shooting_pose.
    - 'bare hands' means punching or slapping with NO weapon linked.
    - 'stabbing' requires a sharp weapon linked.
    - 'shooting_pose' requires a firearm linked.
    - Classes without enough real training data are explicitly DISABLED.
    - All alerts are labeled 'Possible ...' and require human review.
    """

    def __init__(self) -> None:
        cfg = config_manager.get("models.actions", {}) or {}
        self.model_path = config_manager.resolve_path(str(cfg.get("model_path", "ml/models/action_model.pt")))
        self.seq_len = int(cfg.get("sequence_length", 16))
        self.threshold = float(cfg.get("threshold", 0.65))
        self.classes: list[str] = list(cfg.get("classes") or ACTION_CLASSES)
        self.enabled_classes: set[str] = set(cfg.get("enabled_classes") or [])

        self._buffers: dict[tuple[int, int], deque[list[float]]] = {}
        self._model: PoseWeaponGRU | None = None
        self._status = "unavailable"
        self._details = (
            f"Action model not trained yet ({self.model_path.name} missing). "
            "All 6 pose+weapon action classes (normal, punching, slapping, kicking, stabbing, shooting_pose) "
            "are disabled until labelled clips are provided. See docs/ACTION_DATA_NEEDED.md."
        )
        self._load()

    def _load(self) -> None:
        if not self.model_path.exists():
            return
        try:
            ckpt = torch.load(str(self.model_path), map_location="cpu", weights_only=False)
            self.classes = list(ckpt.get("classes") or ACTION_CLASSES)
            self.enabled_classes = set(ckpt.get("enabled_classes") or [])
            self.seq_len = int(ckpt.get("sequence_length", self.seq_len))
            model = PoseWeaponGRU(
                input_dim=int(ckpt.get("input_dim", FEATURE_DIM)),
                hidden_dim=int(ckpt.get("hidden_dim", 48)),
                num_classes=len(self.classes),
            )
            model.load_state_dict(ckpt["state_dict"])
            model.eval()
            self._model = model
            disabled = [c for c in self.classes if c not in self.enabled_classes and c != "normal"]
            self._status = "ready" if self.enabled_classes else "unavailable"
            self._details = (
                f"Loaded {self.model_path.name} | enabled={sorted(self.enabled_classes)} | disabled={disabled}"
            )
        except Exception as exc:
            self._model = None
            self._status = "error"
            self._details = f"Failed loading action model: {exc}"
            logger.exception("ActionRecognizer load error")

    def evaluate(
        self,
        camera_id: int,
        tracks: list[TrackState],
        timestamp: float,
        weapons: list[WeaponCandidate] | None = None,
    ) -> list[dict[str, Any]]:
        if self._model is None or not self.enabled_classes:
            return []
        wps = weapons or []
        events: list[dict[str, Any]] = []

        for tr in tracks:
            if tr.class_name != "person":
                continue
            key = (camera_id, tr.track_id)
            dq = self._buffers.setdefault(key, deque(maxlen=self.seq_len))
            dq.append(extract_pose_weapon_features(tr, wps))
            if len(dq) < self.seq_len:
                continue

            x = torch.tensor([list(dq)], dtype=torch.float32)
            with torch.no_grad():
                probs = torch.softmax(self._model(x), dim=-1)[0].cpu().numpy()
            pred_idx = int(np.argmax(probs))
            pred_cls = self.classes[pred_idx]
            conf = float(probs[pred_idx])

            if pred_cls == "normal" or pred_cls not in self.enabled_classes or conf < self.threshold:
                continue

            linked = [w for w in wps if w.linked_track_id == tr.track_id]
            has_firearm = any(w.group_type == "firearm" for w in linked)
            has_sharp = any(w.group_type == "sharp" for w in linked)
            has_any_weapon = len(linked) > 0

            # Enforce explicit weapon-consistency rules
            if pred_cls == "stabbing" and not has_sharp:
                continue
            if pred_cls == "shooting_pose" and not has_firearm:
                continue

            is_bare_hands = pred_cls in {"punching", "slapping"} and not has_any_weapon
            pretty = pred_cls.replace("_", " ").title()
            label = f"Possible {pretty} (bare hands)" if is_bare_hands else f"Possible {pretty}"
            sev = "critical" if pred_cls in {"stabbing", "shooting_pose"} else "high"
            events.append({
                "camera_id": camera_id,
                "zone_id": tr.in_zones[0] if tr.in_zones else None,
                "event_type": f"action_{pred_cls}",
                "label": label,
                "severity": sev,
                "confidence": round(conf, 3),
                "track_ids": [tr.track_id],
                "is_uncertain": True,
                "explanation": {
                    "rule": f"pose_weapon_gru:{pred_cls}",
                    "model": "pose_weapon_gru",
                    "action_class": pred_cls,
                    "bare_hands": is_bare_hands,
                    "confidence": round(conf, 3),
                    "linked_weapons": [w.class_name for w in linked],
                    "reason": f"Pose sequence model predicted possible {pred_cls.replace('_', ' ')} ({conf:.2f})"
                              + (" with no weapon linked (bare hands)." if is_bare_hands else "."),
                },
                "summary_text": f"Review required: {label} ({sev.upper()}) on camera {camera_id}, person #{tr.track_id} ({conf:.0%}).",
                "cooldown_key": f"action:{camera_id}:{tr.track_id}:{pred_cls}",
                "timestamp": timestamp,
            })
        return events

    def health(self) -> ModelHealth:
        disabled = [c for c in self.classes if c not in self.enabled_classes]
        return ModelHealth(
            model_key="actions",
            provider="pose_weapon_gru",
            version=self.model_path.stem if self._model is not None else "untrained",
            file_path=str(self.model_path),
            status=self._status,
            details=self._details,
            metrics={
                "threshold": self.threshold,
                "sequence_length": self.seq_len,
                "all_classes": self.classes,
                "enabled_classes": sorted(self.enabled_classes),
                "disabled_classes": disabled,
            },
        )
