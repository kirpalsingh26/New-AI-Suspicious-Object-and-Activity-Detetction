from __future__ import annotations

import logging
import math

import numpy as np

from app.core.config import config_manager, select_device
from app.vision.base import BasePoseEstimator
from app.vision.types import ModelHealth, PoseResult, TrackState

logger = logging.getLogger(__name__)


def _torso_angle_from_vertical(kps: list[tuple[float, float, float]]) -> float | None:
    """Compute angle of shoulder-midpoint->hip-midpoint vector from vertical axis (0=upright, 90=horizontal)."""
    if len(kps) < 13:
        return None
    l_sh, r_sh, l_hip, r_hip = kps[5], kps[6], kps[11], kps[12]
    sh_pts = [(p[0], p[1]) for p in (l_sh, r_sh) if p[2] > 0.3]
    hp_pts = [(p[0], p[1]) for p in (l_hip, r_hip) if p[2] > 0.3]
    if not sh_pts or not hp_pts:
        return None
    sx = sum(p[0] for p in sh_pts) / len(sh_pts)
    sy = sum(p[1] for p in sh_pts) / len(sh_pts)
    hx = sum(p[0] for p in hp_pts) / len(hp_pts)
    hy = sum(p[1] for p in hp_pts) / len(hp_pts)
    dx = abs(hx - sx)
    dy = abs(hy - sy)
    if dx < 1e-3 and dy < 1e-3:
        return None
    return round(math.degrees(math.atan2(dx, max(1e-3, dy))), 1)


def infer_activity_from_pose(track: TrackState, pose: PoseResult | None) -> str:
    """Classify coarse activity: walking, running, sitting, standing, falling."""
    run_speed = float(config_manager.get("rules.running.speed_heights_per_sec", 1.6))
    bw = max(1.0, track.bbox[2] - track.bbox[0])
    bh = max(1.0, track.bbox[3] - track.bbox[1])
    ratio = bw / bh

    if pose and pose.torso_angle_deg is not None and pose.torso_angle_deg >= 55.0:
        return "falling"
    if ratio >= 1.2:
        return "falling"
    if track.speed_hps >= run_speed:
        return "running"
    if track.speed_hps >= 0.35:
        return "walking"

    if pose and len(pose.keypoints) >= 17:
        # Simple sitting heuristic: hip-to-knee vertical span markedly smaller than shoulder-to-hip span
        l_sh, l_hip, l_knee = pose.keypoints[5], pose.keypoints[11], pose.keypoints[13]
        if l_sh[2] > 0.3 and l_hip[2] > 0.3 and l_knee[2] > 0.3:
            torso_h = abs(l_hip[1] - l_sh[1])
            thigh_h = abs(l_knee[1] - l_hip[1])
            if torso_h > 10 and thigh_h < torso_h * 0.45:
                return "sitting"
    return "standing"


class YoloPoseEstimator(BasePoseEstimator):
    """Ultralytics YOLO-Pose estimator matching skeletons to tracked person boxes."""

    def __init__(self) -> None:
        cfg = config_manager.get("models.pose", {}) or {}
        self.enabled = bool(cfg.get("enabled", True))
        self.confidence = float(cfg.get("confidence", 0.35))
        self.model_path = config_manager.resolve_path(str(cfg.get("path", "ml/models/yolo11n-pose.pt")))
        self.device = select_device(str(config_manager.get("system.device", "auto")))
        self._model = None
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
            self._details = f"Weights file missing: {self.model_path.name}"
            return
        try:
            from ultralytics import YOLO

            self._model = YOLO(str(self.model_path))
            self._status = "ready"
            self._details = f"Loaded {self.model_path.name} on {self.device}"
        except Exception as exc:
            self._model = None
            self._status = "error"
            self._details = f"Failed to load pose model: {exc}"
            logger.exception("Pose load error")

    def estimate(self, frame: np.ndarray, tracks: list[TrackState]) -> dict[int, PoseResult]:
        out: dict[int, PoseResult] = {}
        persons = [t for t in tracks if t.class_name == "person"]
        if not self.enabled or self._model is None or not persons:
            return out

        try:
            results = self._model.predict(
                source=frame,
                conf=self.confidence,
                device=self.device,
                verbose=False,
            )
        except Exception:
            if self.device != "cpu":
                self.device = "cpu"
                results = self._model.predict(source=frame, conf=self.confidence, device="cpu", verbose=False)
            else:
                logger.exception("Pose inference failed")
                return out

        if not results or results[0].keypoints is None or results[0].boxes is None:
            return out
        res = results[0]
        boxes = res.boxes.xyxy.cpu().numpy()
        kps_xy = res.keypoints.xy.cpu().numpy()
        kps_conf = res.keypoints.conf.cpu().numpy() if res.keypoints.conf is not None else np.ones(kps_xy.shape[:2])

        for tr in persons:
            best_iou = 0.25
            best_idx = -1
            tx1, ty1, tx2, ty2 = tr.bbox
            ta = max(1.0, (tx2 - tx1) * (ty2 - ty1))
            for i, b in enumerate(boxes):
                ix1 = max(tx1, float(b[0]))
                iy1 = max(ty1, float(b[1]))
                ix2 = min(tx2, float(b[2]))
                iy2 = min(ty2, float(b[3]))
                inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
                ba = max(1.0, (float(b[2]) - float(b[0])) * (float(b[3]) - float(b[1])))
                iou = inter / (ta + ba - inter)
                if iou > best_iou:
                    best_iou = iou
                    best_idx = i
            if best_idx >= 0:
                pts = [
                    (round(float(kps_xy[best_idx, k, 0]), 1), round(float(kps_xy[best_idx, k, 1]), 1), round(float(kps_conf[best_idx, k]), 3))
                    for k in range(kps_xy.shape[1])
                ]
                ratio = (tx2 - tx1) / max(1.0, ty2 - ty1)
                pose = PoseResult(
                    track_id=tr.track_id,
                    keypoints=pts,
                    torso_angle_deg=_torso_angle_from_vertical(pts),
                    aspect_ratio=round(ratio, 3),
                )
                tr.pose = pose
                tr.activity = infer_activity_from_pose(tr, pose)
                out[tr.track_id] = pose
            else:
                tr.activity = infer_activity_from_pose(tr, None)
        return out

    def health(self) -> ModelHealth:
        return ModelHealth(
            model_key="pose",
            provider="ultralytics_pose",
            version=self.model_path.stem,
            file_path=str(self.model_path),
            status=self._status,
            details=self._details,
            metrics={"device": self.device, "confidence": self.confidence},
        )
