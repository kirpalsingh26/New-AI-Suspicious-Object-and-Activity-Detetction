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
    "stick_rod": ("blunt", "long"),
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


def _box_iou(a: tuple[float, float, float, float], b: tuple[float, float, float, float]) -> float:
    ix1, iy1 = max(a[0], b[0]), max(a[1], b[1])
    ix2, iy2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    if inter <= 0:
        return 0.0
    aa = max(0.0, a[2] - a[0]) * max(0.0, a[3] - a[1])
    ab = max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])
    return inter / max(1e-6, aa + ab - inter)


def _nms_candidates(
    items: list[tuple[tuple[float, float, float, float], str, str, str, float, str]],
    iou_thresh: float = 0.5,
) -> list[tuple[tuple[float, float, float, float], str, str, str, float, str]]:
    """Class-aware greedy NMS to merge full-frame and enlarged hand-crop weapon boxes."""
    ordered = sorted(items, key=lambda x: x[4], reverse=True)
    kept: list[tuple[tuple[float, float, float, float], str, str, str, float, str]] = []
    for cand in ordered:
        if any(k[1] == cand[1] and _box_iou(k[0], cand[0]) >= iou_thresh for k in kept):
            continue
        kept.append(cand)
    return kept


class WeaponDetector(BaseWeaponDetector):
    """Weapon detector running on BOTH full frame AND enlarged crops around each person's hands.

    - Prefers custom weights at `models.weapons.path` (default `ml/models/weapons.pt`),
      and also checks legacy `ml/models/weapon_detector.pt`.
    - When custom weights are absent, runs transparently as `coco_proxy` (ONLY `knife`,
      `scissors`, `baseball bat`) and still runs enlarged hand crops via the shared YOLO detector!
    - ALWAYS surfaces detected weapons even if they cannot be linked to a hand.
    """

    def __init__(self, proxy_yolo_model: Any | None = None) -> None:
        cfg = config_manager.get("models.weapons", {}) or {}
        primary = config_manager.resolve_path(str(cfg.get("path", "ml/models/weapons.pt")))
        legacy = config_manager.resolve_path("ml/models/weapon_detector.pt")
        self.model_path = primary if primary.exists() or not legacy.exists() else legacy

        self.coco_proxy_enabled = bool(cfg.get("coco_proxy_enabled", True))
        self.confidence = float(cfg.get("confidence", 0.30))
        self.per_class_thresholds: dict[str, float] = {
            str(k).lower(): float(v) for k, v in (cfg.get("per_class_thresholds") or {}).items()
        }
        self.imgsz = int(cfg.get("imgsz", 640))
        self.hand_crop_enabled = bool(cfg.get("hand_crop_enabled", True))
        self.hand_crop_padding_ratio = float(cfg.get("hand_crop_padding_ratio", 0.25))
        self.hand_crop_imgsz = int(cfg.get("hand_crop_imgsz", 416))
        self.hand_crop_max_area_ratio = float(cfg.get("hand_crop_max_area_ratio", 0.65))
        self.window_frames = int(cfg.get("window_frames", 10))
        self.frames_required = int(cfg.get("frames_required", 5))
        self.hand_link_radius_ratio = float(cfg.get("hand_link_radius_ratio", 0.35))
        self.device = select_device(str(config_manager.get("system.device", "auto")))

        self._proxy_yolo_model = proxy_yolo_model
        self._model = None
        self._status = "unavailable"
        self._details = "Not loaded"
        self._hit_windows: dict[tuple[int, str], deque[bool]] = {}
        self._load()

    def set_proxy_model(self, yolo_model: Any | None) -> None:
        self._proxy_yolo_model = yolo_model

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
                "Using COCO proxy ONLY for knife, scissors, baseball bat (full frame + hand crops). "
                "Handgun/long gun/axe/stick detection unavailable until ml/models/weapons.pt is trained."
            )
        else:
            self._status = "unavailable"
            self._details = f"Custom weights missing: {self.model_path.name}"

    def _classify_weapon(self, raw_name: str, is_proxy: bool = False) -> tuple[str, str, str] | None:
        key = raw_name.strip().lower()
        if is_proxy:
            mapped = COCO_WEAPON_PROXY_MAP.get(key)
            if not mapped:
                return None
            key = mapped
        if key in WEAPON_TAXONOMY:
            grp, length = WEAPON_TAXONOMY[key]
            canonical = "bat" if key == "baseball bat" else key
            return canonical, grp, length
        return None

    def _hand_crop_regions(self, frame: np.ndarray, tracks: list[TrackState]) -> list[tuple[int, int, int, int]]:
        """Collect enlarged square ROIs around each person's detected hands or pose wrists."""
        if not self.hand_crop_enabled or frame is None:
            return []
        fh, fw = frame.shape[:2]
        crops: list[tuple[int, int, int, int]] = []
        for tr in tracks:
            if tr.class_name != "person":
                continue
            half_sz = max(64, int(tr.height_px * self.hand_crop_padding_ratio))
            centers: list[tuple[float, float]] = []
            if tr.hands:
                for h in tr.hands:
                    centers.append(h.wrist_px)
            elif tr.pose and len(tr.pose.keypoints) >= 11:
                for idx in (9, 10):
                    kx, ky, kc = tr.pose.keypoints[idx]
                    if kc > 0.25:
                        centers.append((kx, ky))
            for cx, cy in centers:
                x1 = max(0, int(cx - half_sz))
                y1 = max(0, int(cy - half_sz))
                x2 = min(fw, int(cx + half_sz))
                y2 = min(fh, int(cy + half_sz))
                if (x2 - x1) >= 48 and (y2 - y1) >= 48:
                    crops.append((x1, y1, x2, y2))
        return crops

    def _run_yolo_on_image(
        self,
        model: Any,
        image: np.ndarray,
        imgsz: int,
        offset_xy: tuple[int, int],
        is_proxy: bool,
        src_tag: str,
    ) -> list[tuple[tuple[float, float, float, float], str, str, str, float, str]]:
        out: list[tuple[tuple[float, float, float, float], str, str, str, float, str]] = []
        if model is None or image is None or image.size == 0:
            return out
        ox, oy = offset_xy
        try:
            min_pred_conf = min([self.confidence] + list(self.per_class_thresholds.values())) if self.per_class_thresholds else self.confidence
            results = model.predict(
                source=image,
                conf=max(0.10, min_pred_conf),
                imgsz=imgsz,
                device=self.device,
                verbose=False,
            )
        except Exception:
            logger.exception("Weapon YOLO inference failed (%s)", src_tag)
            return out
        if not results or results[0].boxes is None:
            return out
        res = results[0]
        names = res.names or {}
        for box, conf, cls_id in zip(
            res.boxes.xyxy.cpu().numpy(),
            res.boxes.conf.cpu().numpy(),
            res.boxes.cls.cpu().numpy().astype(int),
        ):
            raw_cls = str(names.get(int(cls_id), ""))
            info = self._classify_weapon(raw_cls, is_proxy=is_proxy)
            if info:
                canonical, grp, length = info
                req_conf = self.per_class_thresholds.get(canonical.lower(), self.confidence)
                if float(conf) < req_conf:
                    continue
                # Guard against zoomed hand-crop hallucinating a whole torso/arm/vest as a weapon
                if "hand_crop" in src_tag:
                    ih, iw = image.shape[:2]
                    crop_area = max(1.0, float(iw * ih))
                    box_area = max(0.0, float(box[2] - box[0])) * max(0.0, float(box[3] - box[1]))
                    if (box_area / crop_area) > self.hand_crop_max_area_ratio:
                        continue
                bbox = (float(box[0]) + ox, float(box[1]) + oy, float(box[2]) + ox, float(box[3]) + oy)
                out.append((bbox, canonical, grp, length, float(conf), src_tag))
        return out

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
            if tr.hands:
                for hand in tr.hands:
                    d = math.hypot(wcx - hand.wrist_px[0], wcy - hand.wrist_px[1])
                    if d <= radius and d < best_dist:
                        best_dist = d
                        best_track = tr.track_id
                        best_hand = hand.handedness
            elif tr.pose and len(tr.pose.keypoints) >= 11:
                for idx, hname in ((9, "Left"), (10, "Right")):
                    kx, ky, kc = tr.pose.keypoints[idx]
                    if kc > 0.25:
                        d = math.hypot(wcx - kx, wcy - ky)
                        if d <= radius and d < best_dist:
                            best_dist = d
                            best_track = tr.track_id
                            best_hand = hname
            if best_track is None:
                x1, y1, x2, y2 = tr.bbox
                pad = 24.0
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
            # 1. Full-frame pass
            raw_candidates.extend(
                self._run_yolo_on_image(self._model, frame, self.imgsz, (0, 0), is_proxy=False, src_tag="custom")
            )
            # 2. Enlarged hand-crop passes
            for (cx1, cy1, cx2, cy2) in self._hand_crop_regions(frame, tracks):
                crop = frame[cy1:cy2, cx1:cx2]
                raw_candidates.extend(
                    self._run_yolo_on_image(self._model, crop, self.hand_crop_imgsz, (cx1, cy1), is_proxy=False, src_tag="custom_hand_crop")
                )
        elif self.coco_proxy_enabled:
            # 1. Reuse full-frame COCO detections already computed
            for d in detections:
                info = self._classify_weapon(d.class_name, is_proxy=True)
                if info and d.confidence >= self.confidence:
                    canonical, grp, length = info
                    raw_candidates.append((d.bbox, canonical, grp, length, d.confidence, "coco_proxy"))
            # 2. Enlarged hand-crop pass using shared YOLO detector model (if provided)
            if self._proxy_yolo_model is not None:
                for (cx1, cy1, cx2, cy2) in self._hand_crop_regions(frame, tracks):
                    crop = frame[cy1:cy2, cx1:cx2]
                    raw_candidates.extend(
                        self._run_yolo_on_image(
                            self._proxy_yolo_model, crop, self.hand_crop_imgsz, (cx1, cy1), is_proxy=True, src_tag="coco_proxy_hand_crop"
                        )
                    )

        merged = _nms_candidates(raw_candidates, iou_thresh=0.5)

        seen_keys: set[tuple[int, str]] = set()
        out: list[WeaponCandidate] = []
        for bbox, cname, grp, length, conf, src_model in merged:
            tid, hand = self._link_to_person(bbox, tracks)
            # ALWAYS include detected weapons even if they cannot be linked to a hand (tid=None)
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
                    linked_hand=hand or "unlinked",
                    source_model=src_model,
                    consecutive_hits=hits,
                    window_size=self.window_frames,
                )
            )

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
                "imgsz": self.imgsz,
                "hand_crop_enabled": self.hand_crop_enabled,
                "hand_crop_imgsz": self.hand_crop_imgsz,
                "require_hand_link": False,
                "supported_classes": (
                    sorted(set(WEAPON_TAXONOMY.keys()))
                    if self._model is not None
                    else list(COCO_WEAPON_PROXY_MAP.values())
                ),
            },
        )
