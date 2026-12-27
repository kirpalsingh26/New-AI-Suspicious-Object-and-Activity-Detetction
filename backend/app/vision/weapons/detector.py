from __future__ import annotations

import logging
import math
from collections import deque
from typing import Any

import numpy as np

from app.core.config import config_manager, select_device
from app.vision.base import BaseWeaponDetector
from app.vision.types import Detection, ModelHealth, TrackState, WeaponCandidate

logger = logging.getLogger(__name__)

# Grouping taxonomy required by specification
WEAPON_TAXONOMY: dict[str, tuple[str, str]] = {
    # class_name -> (group_type: firearm|sharp|blunt, length_class: short|long)
    "handgun": ("firearm", "short"),
    "pistol": ("firearm", "short"),
    "gun": ("firearm", "short"),
    "long gun": ("firearm", "long"),
    "rifle": ("firearm", "long"),
    "shotgun": ("firearm", "long"),
    "knife": ("sharp", "short"),
    "scissors": ("sharp", "short"),
    "axe": ("sharp", "long"),
    "bat": ("blunt", "long"),
    "baseball bat": ("blunt", "long"),
    "stick": ("blunt", "long"),
    "rod": ("blunt", "long"),
    "stick or rod": ("blunt", "long"),
    "club": ("blunt", "long"),
}

COCO_WEAPON_PROXY_MAP: dict[str, str] = {
    "knife": "knife",
    "scissors": "scissors",
    "baseball bat": "bat",
}


class WeaponDetector(BaseWeaponDetector):
    """Weapon detector with hand-keypoint person linking and N-of-M frame voting.

    Uses custom YOLO weights when present (`models.weapons.path`).
    If missing, marks itself `proxy` and uses COCO knife/scissors/baseball bat detections honestly.
    """

    def __init__(self) -> None:
        cfg = config_manager.get("models.weapons", {}) or {}
        self.model_path = config_manager.resolve_path(str(cfg.get("path", "ml/models/weapon_detector.pt")))
        self.coco_proxy_enabled = bool(cfg.get("coco_proxy_enabled", True))
        self.confidence = float(cfg.get("confidence", 0.40))
        self.window_frames = int(cfg.get("window_frames", 12))
        self.frames_required = int(cfg.get("frames_required", 8))
        self.hand_link_radius_ratio = float(cfg.get("hand_link_radius_ratio", 0.35))
        self.device = select_device(str(config_manager.get("system.device", "auto")))

        self._model = None
        self._status = "unavailable"
        self._details = "Not loaded"
        # Rolling window per (camera_id, track_id, weapon_class) -> deque of booleans
        self._hit_windows: dict[tuple[int, str], deque[bool]] = {}
        self._load()

    def _load(self) -> None:
        if self.model_path.exists():
            try:
                from ultralytics import YOLO

                self._model = YOLO(str(self.model_path))
                self._status = "ready"
                self._details = f"Custom weapon detector loaded: {self.model_path.name} ({self.device})"
                return
            except Exception as exc:
                self._model = None
                self._status = "error"
                self._details = f"Failed loading custom weapon model: {exc}"
                logger.exception("WeaponDetector load error")
                return

        if self.coco_proxy_enabled:
            self._status = "proxy"
            self._details = (
                f"Custom weights missing ({self.model_path.name}). "
                "Using COCO proxy ONLY for knife, scissors, baseball bat. "
                "Firearms/axe/stick detection unavailable until custom model is trained."
            )
        else:
            self._status = "unavailable"
            self._details = f"Custom weights missing: {self.model_path.name}"

    def _classify_weapon(self, raw_name: str) -> tuple[str, str, str] | None:
        key = raw_name.strip().lower()
        if key in WEAPON_TAXONOMY:
            grp, length = WEAPON_TAXONOMY[key]
            canonical = "bat" if key == "baseball bat" else key
            return canonical, grp, length
        return None

    def _link_to_person(
        self,
        wp_bbox: tuple[float, float, float, float],
        tracks: list[TrackState],
    ) -> tuple[int | None, str | None]:
        wcx = (wp_bbox[0] + wp_bbox[2]) * 0.5
        wcy = (wp_bbox[1] + wp_bbox[3]) * 0.5
        best_track: int | None = None
        best_hand: str | None = None
        best_dist = float("inf")

        for tr in tracks:
            if tr.class_name != "person":
                continue
            radius = max(35.0, tr.height_px * self.hand_link_radius_ratio)
            # First prefer hand keypoints from MediaPipe Hands
            if tr.hands:
                for hand in tr.hands:
                    d = math.hypot(wcx - hand.wrist_px[0], wcy - hand.wrist_px[1])
                    if d <= radius and d < best_dist:
                        best_dist = d
                        best_track = tr.track_id
                        best_hand = hand.handedness
            # Fallback to pose wrist keypoints (COCO indices 9=left_wrist, 10=right_wrist)
            elif tr.pose and len(tr.pose.keypoints) >= 11:
                for idx, hname in ((9, "Left"), (10, "Right")):
                    kx, ky, kc = tr.pose.keypoints[idx]
                    if kc > 0.3:
                        d = math.hypot(wcx - kx, wcy - ky)
                        if d <= radius and d < best_dist:
                            best_dist = d
                            best_track = tr.track_id
                            best_hand = hname
            # Last fallback: weapon center inside/near person bbox
            if best_track is None:
                x1, y1, x2, y2 = tr.bbox
                pad = 20.0
                if (x1 - pad) <= wcx <= (x2 + pad) and (y1 - pad) <= wcy <= (y2 + pad):
                    d = math.hypot(wcx - tr.center[0], wcy - tr.center[1])
                    if d < best_dist:
                        best_dist = d
                        best_track = tr.track_id
                        best_hand = "bbox"
        return best_track, best_hand

    def detect(self, frame: np.ndarray, detections: list[Detection], tracks: list[TrackState]) -> list[WeaponCandidate]:
        raw_candidates: list[tuple[tuple[float, float, float, float], str, str, str, float, str]] = []

        if self._model is not None:
            try:
                results = self._model.predict(
                    source=frame,
                    conf=self.confidence,
                    device=self.device,
                    verbose=False,
                )
                if results and results[0].boxes is not None:
                    res = results[0]
                    names = res.names or {}
                    for box, conf, cls_id in zip(
                        res.boxes.xyxy.cpu().numpy(),
                        res.boxes.conf.cpu().numpy(),
                        res.boxes.cls.cpu().numpy().astype(int),
                    ):
                        cls_name = str(names.get(int(cls_id), ""))
                        info = self._classify_weapon(cls_name)
                        if info:
                            canonical, grp, length = info
                            raw_candidates.append(
                                ((float(box[0]), float(box[1]), float(box[2]), float(box[3])), canonical, grp, length, float(conf), "custom")
                            )
            except Exception:
                logger.exception("Custom weapon inference failed")
        elif self.coco_proxy_enabled:
            for d in detections:
                mapped = COCO_WEAPON_PROXY_MAP.get(d.class_name.lower())
                if mapped and d.confidence >= self.confidence:
                    info = self._classify_weapon(mapped)
                    if info:
                        canonical, grp, length = info
                        raw_candidates.append((d.bbox, canonical, grp, length, d.confidence, "coco_proxy"))

        seen_keys: set[tuple[int, str]] = set()
        out: list[WeaponCandidate] = []
        for bbox, cname, grp, length, conf, src_model in raw_candidates:
            tid, hand = self._link_to_person(bbox, tracks)
            key = (tid if tid is not None else -1, cname)
            seen_keys.add(key)
            dq = self._hit_windows.setdefault(key, deque(maxlen=self.window_frames))
            dq.append(True)
            hits = sum(1 for x in dq if x)
            out.append(
                WeaponCandidate(
                    bbox=bbox,
                    class_name=cname,
                    group_type=grp,
                    length_class=length,
                    confidence=round(conf, 4),
                    linked_track_id=tid,
                    linked_hand=hand,
                    source_model=src_model,
                    consecutive_hits=hits,
                    window_size=self.window_frames,
                )
            )

        # Record misses for non-seen active windows and prune empty windows
        stale: list[tuple[int, str]] = []
        for key, dq in self._hit_windows.items():
            if key not in seen_keys:
                dq.append(False)
                if not any(dq):
                    stale.append(key)
        for key in stale:
            del self._hit_windows[key]

        return out

    def health(self) -> ModelHealth:
        return ModelHealth(
            model_key="weapons",
            provider="yolo_weapon_custom" if self._model is not None else "coco_proxy",
            version=self.model_path.stem if self._model is not None else "coco-proxy",
            file_path=str(self.model_path),
            status=self._status,
            details=self._details,
            metrics={
                "frames_required": self.frames_required,
                "window_frames": self.window_frames,
                "confidence": self.confidence,
                "supported_classes": sorted(set(k for k in WEAPON_TAXONOMY.keys())) if self._model is not None else list(COCO_WEAPON_PROXY_MAP.values()),
            },
        )
