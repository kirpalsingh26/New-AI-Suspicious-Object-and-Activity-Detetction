from __future__ import annotations

import logging
import math

import cv2
import numpy as np

from app.core.config import config_manager
from app.vision.base import BaseHandAnalyzer
from app.vision.types import Detection, HandResult, ModelHealth, TrackState

logger = logging.getLogger(__name__)


class MediaPipeHandAnalyzer(BaseHandAnalyzer):
    """MediaPipe Tasks HandLandmarker executed on cropped person regions only."""

    def __init__(self) -> None:
        cfg = config_manager.get("models.hands", {}) or {}
        self.enabled = bool(cfg.get("enabled", True))
        self.min_person_height_px = int(cfg.get("min_person_height_px", 120))
        self.model_path = config_manager.resolve_path(str(cfg.get("path", "ml/models/hand_landmarker.task")))
        self._detector = None
        self._status = "unavailable"
        self._details = "Not loaded"
        self._load()

    def _load(self) -> None:
        if not self.enabled:
            self._status = "unavailable"
            self._details = "Disabled in config"
            return
        if not self.model_path.exists():
            self._status = "unavailable"
            self._details = f"Task model missing: {self.model_path.name}"
            return
        try:
            import mediapipe as mp
            from mediapipe.tasks import python as mp_python
            from mediapipe.tasks.python import vision as mp_vision

            self._mp = mp
            base = mp_python.BaseOptions(model_asset_path=str(self.model_path))
            opts = mp_vision.HandLandmarkerOptions(
                base_options=base,
                running_mode=mp_vision.RunningMode.IMAGE,
                num_hands=2,
                min_hand_detection_confidence=0.45,
            )
            self._detector = mp_vision.HandLandmarker.create_from_options(opts)
            self._status = "ready"
            self._details = f"Loaded MediaPipe {self.model_path.name}"
        except Exception as exc:
            self._detector = None
            self._status = "error"
            self._details = f"Failed loading MediaPipe Hands: {exc}"
            logger.exception("Hand analyzer load error")

    def analyze(self, frame: np.ndarray, tracks: list[TrackState], detections: list[Detection]) -> dict[int, list[HandResult]]:
        out: dict[int, list[HandResult]] = {}
        if not self.enabled or self._detector is None:
            return out

        fh, fw = frame.shape[:2]
        non_persons = [d for d in detections if d.class_name != "person"]

        for tr in tracks:
            if tr.class_name != "person":
                continue
            if tr.height_px < self.min_person_height_px:
                continue
            x1, y1, x2, y2 = [int(v) for v in tr.bbox]
            pad = int(tr.height_px * 0.08)
            cx1, cy1 = max(0, x1 - pad), max(0, y1 - pad)
            cx2, cy2 = min(fw, x2 + pad), min(fh, y2 + pad)
            crop = frame[cy1:cy2, cx1:cx2]
            if crop.size == 0 or crop.shape[0] < 32 or crop.shape[1] < 32:
                continue

            rgb = cv2.cvtColor(crop, cv2.COLOR_BGR2RGB)
            mp_img = self._mp.Image(image_format=self._mp.ImageFormat.SRGB, data=rgb)
            try:
                res = self._detector.detect(mp_img)
            except Exception:
                continue

            hands: list[HandResult] = []
            ch, cw = crop.shape[:2]
            shoulder_y = y1 + (y2 - y1) * 0.25
            if tr.pose and len(tr.pose.keypoints) >= 7:
                sh_ys = [tr.pose.keypoints[k][1] for k in (5, 6) if tr.pose.keypoints[k][2] > 0.3]
                if sh_ys:
                    shoulder_y = sum(sh_ys) / len(sh_ys)

            for idx, lms in enumerate(res.hand_landmarks or []):
                handed = "unknown"
                if res.handedness and idx < len(res.handedness) and res.handedness[idx]:
                    handed = str(res.handedness[idx][0].category_name)
                pts_px = [(round(cx1 + lm.x * cw, 1), round(cy1 + lm.y * ch, 1)) for lm in lms]
                wrist = pts_px[0]
                raised = wrist[1] < shoulder_y

                # Identify objects near wrist
                nearby: list[str] = []
                near_r = max(35.0, tr.height_px * 0.25)
                for obj in non_persons:
                    ocx = (obj.bbox[0] + obj.bbox[2]) * 0.5
                    ocy = (obj.bbox[1] + obj.bbox[3]) * 0.5
                    if math.hypot(wrist[0] - ocx, wrist[1] - ocy) <= near_r:
                        nearby.append(obj.class_name)

                hands.append(
                    HandResult(
                        track_id=tr.track_id,
                        handedness=handed,
                        landmarks=pts_px,
                        wrist_px=wrist,
                        raised=raised,
                        nearby_objects=nearby,
                    )
                )
            if hands:
                tr.hands = hands
                out[tr.track_id] = hands
        return out

    def health(self) -> ModelHealth:
        return ModelHealth(
            model_key="hands",
            provider="mediapipe_hands",
            version=self.model_path.stem,
            file_path=str(self.model_path),
            status=self._status,
            details=self._details,
            metrics={"min_person_height_px": self.min_person_height_px},
        )
