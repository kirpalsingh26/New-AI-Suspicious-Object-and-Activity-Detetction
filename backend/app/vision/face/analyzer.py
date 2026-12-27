from __future__ import annotations

import logging

import cv2
import numpy as np

from app.core.config import config_manager
from app.vision.base import BaseFaceAnalyzer
from app.vision.types import FaceResult, ModelHealth, TrackState

logger = logging.getLogger(__name__)


class MediaPipeFaceAnalyzer(BaseFaceAnalyzer):
    """Privacy-safe FaceLandmarker analyzing ONLY visibility, coarse head direction & lower-face covering.

    Explicitly does NOT perform identity recognition or infer emotion, gender, race, or criminal intent.
    Reports 'not visible' whenever face region is too small or blurred instead of guessing.
    """

    def __init__(self) -> None:
        cfg = config_manager.get("models.face", {}) or {}
        self.enabled = bool(cfg.get("enabled", True))
        self.min_person_height_px = int(cfg.get("min_person_height_px", 120))
        self.min_face_size_px = int(cfg.get("min_face_size_px", 48))
        self.blur_variance_thresh = 35.0
        self.model_path = config_manager.resolve_path(str(cfg.get("path", "ml/models/face_landmarker.task")))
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
            opts = mp_vision.FaceLandmarkerOptions(
                base_options=base,
                running_mode=mp_vision.RunningMode.IMAGE,
                num_faces=1,
                min_face_detection_confidence=0.45,
                output_face_blendshapes=False,  # explicitly off: no emotion inference
                output_facial_transformation_matrixes=False,
            )
            self._detector = mp_vision.FaceLandmarker.create_from_options(opts)
            self._status = "ready"
            self._details = f"Loaded MediaPipe {self.model_path.name} (no identity/emotion)"
        except Exception as exc:
            self._detector = None
            self._status = "error"
            self._details = f"Failed loading MediaPipe Face: {exc}"
            logger.exception("Face analyzer load error")

    def analyze(self, frame: np.ndarray, tracks: list[TrackState]) -> dict[int, FaceResult]:
        out: dict[int, FaceResult] = {}
        if not self.enabled or self._detector is None:
            return out

        fh, fw = frame.shape[:2]
        for tr in tracks:
            if tr.class_name != "person":
                continue
            if tr.height_px < self.min_person_height_px:
                res_obj = FaceResult(track_id=tr.track_id, visible=False, status="not visible", reason="person too small")
                tr.face = res_obj
                out[tr.track_id] = res_obj
                continue

            x1, y1, x2, y2 = [int(v) for v in tr.bbox]
            head_y2 = int(y1 + (y2 - y1) * 0.32)
            cx1, cy1 = max(0, x1), max(0, y1)
            cx2, cy2 = min(fw, x2), min(fh, head_y2)
            crop = frame[cy1:cy2, cx1:cx2]
            if crop.size == 0 or crop.shape[0] < self.min_face_size_px or crop.shape[1] < self.min_face_size_px:
                res_obj = FaceResult(track_id=tr.track_id, visible=False, status="not visible", reason="head crop too small")
                tr.face = res_obj
                out[tr.track_id] = res_obj
                continue

            gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
            sharpness = float(cv2.Laplacian(gray, cv2.CV_64F).var())
            if sharpness < self.blur_variance_thresh:
                res_obj = FaceResult(track_id=tr.track_id, visible=False, status="not visible", reason=f"blurred (laplacian={sharpness:.1f})")
                tr.face = res_obj
                out[tr.track_id] = res_obj
                continue

            rgb = cv2.cvtColor(crop, cv2.COLOR_BGR2RGB)
            mp_img = self._mp.Image(image_format=self._mp.ImageFormat.SRGB, data=rgb)
            try:
                res = self._detector.detect(mp_img)
            except Exception:
                continue

            if not res.face_landmarks:
                # If upper head region is clearly sharp/large but no face mesh found, check if pose sees head -> possibly covered
                covered_hint = False
                if tr.pose and len(tr.pose.keypoints) >= 3:
                    nose, l_eye, r_eye = tr.pose.keypoints[0], tr.pose.keypoints[1], tr.pose.keypoints[2]
                    if (l_eye[2] > 0.5 or r_eye[2] > 0.5) and nose[2] < 0.45:
                        covered_hint = True
                if covered_hint:
                    res_obj = FaceResult(
                        track_id=tr.track_id,
                        visible=True,
                        bbox=(float(cx1), float(cy1), float(cx2), float(cy2)),
                        head_direction="unknown",
                        covered=True,
                        status="covered",
                        reason="eyes visible via pose while lower face mesh obscured",
                    )
                else:
                    res_obj = FaceResult(track_id=tr.track_id, visible=False, status="not visible", reason="face mesh not detected")
                tr.face = res_obj
                out[tr.track_id] = res_obj
                continue

            lms = res.face_landmarks[0]
            ch, cw = crop.shape[:2]
            xs = [cx1 + lm.x * cw for lm in lms]
            ys = [cy1 + lm.y * ch for lm in lms]
            fbbox = (round(min(xs), 1), round(min(ys), 1), round(max(xs), 1), round(max(ys), 1))

            # Coarse head yaw/pitch direction from nose tip (1), left cheek (234), right cheek (454), forehead (10), chin (152)
            nose = lms[1]
            left_c = lms[234]
            right_c = lms[454]
            forehead = lms[10]
            chin = lms[152]

            span_x = max(1e-4, abs(right_c.x - left_c.x))
            yaw_ratio = (nose.x - left_c.x) / span_x  # 0.5 centered
            span_y = max(1e-4, abs(chin.y - forehead.y))
            pitch_ratio = (nose.y - forehead.y) / span_y  # ~0.55 centered

            if yaw_ratio < 0.36:
                direction = "right"
            elif yaw_ratio > 0.64:
                direction = "left"
            elif pitch_ratio < 0.44:
                direction = "up"
            elif pitch_ratio > 0.68:
                direction = "down"
            else:
                direction = "forward"

            res_obj = FaceResult(
                track_id=tr.track_id,
                visible=True,
                bbox=fbbox,
                head_direction=direction,
                covered=False,
                status="visible",
                reason="clear face landmarks detected",
            )
            tr.face = res_obj
            out[tr.track_id] = res_obj
        return out

    def health(self) -> ModelHealth:
        return ModelHealth(
            model_key="face",
            provider="mediapipe_face",
            version=self.model_path.stem,
            file_path=str(self.model_path),
            status=self._status,
            details=self._details,
            metrics={
                "min_person_height_px": self.min_person_height_px,
                "min_face_size_px": self.min_face_size_px,
                "identity_recognition": False,
                "emotion_inference": False,
            },
        )
