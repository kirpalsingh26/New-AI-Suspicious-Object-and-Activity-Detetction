from __future__ import annotations

import logging
import math
import threading
import uuid
from collections import Counter, deque
from dataclasses import dataclass
from typing import Any

import numpy as np

from app.core.config import config_manager, select_device
from app.vision.base import BaseWeaponDetector
from app.vision.types import Detection, ModelHealth, TrackState, WeaponCandidate

logger = logging.getLogger(__name__)

# Canonical runtime labels. Source dataset/model aliases are normalized before voting.
WEAPON_CLASS_ALIASES = {
    "gun": "handgun",
    "pistol": "handgun",
    "handgun": "handgun",
    "rifle": "long_gun",
    "shotgun": "long_gun",
    "long gun": "long_gun",
    "long_gun": "long_gun",
    "bat": "bat",
    "baseball bat": "bat",
    "baseball_bat": "bat",
    "club": "bat",
    "rod": "stick_rod",
    "stick": "stick_rod",
    "stick or rod": "stick_rod",
    "stick_rod": "stick_rod",
    "knife": "knife",
    "scissors": "scissors",
    "axe": "axe",
}

WEAPON_TAXONOMY: dict[str, tuple[str, str]] = {
    # class_name -> (group_type: firearm|sharp|blunt, length_class: short|long)
    "handgun": ("firearm", "short"),
    "long_gun": ("firearm", "long"),
    "knife": ("sharp", "short"),
    "scissors": ("sharp", "short"),
    "axe": ("sharp", "long"),
    "bat": ("blunt", "long"),
    "stick_rod": ("blunt", "long"),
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


def _same_object_boxes(
    a: tuple[float, float, float, float],
    b: tuple[float, float, float, float],
    iou_thresh: float,
    nested_overlap_thresh: float,
) -> bool:
    overlap = _box_iou(a, b)
    ix1, iy1 = max(a[0], b[0]), max(a[1], b[1])
    ix2, iy2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    area_a = max(0.0, a[2] - a[0]) * max(0.0, a[3] - a[1])
    area_b = max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])
    if inter / max(1e-6, min(area_a, area_b)) >= nested_overlap_thresh:
        return True
    if overlap < iou_thresh:
        return False
    center_a = ((a[0] + a[2]) / 2, (a[1] + a[3]) / 2)
    center_b = ((b[0] + b[2]) / 2, (b[1] + b[3]) / 2)
    distance = math.hypot(center_a[0] - center_b[0], center_a[1] - center_b[1])
    diag_a = math.hypot(max(0.0, a[2] - a[0]), max(0.0, a[3] - a[1]))
    diag_b = math.hypot(max(0.0, b[2] - b[0]), max(0.0, b[3] - b[1]))
    return distance <= max(4.0, 0.2 * min(diag_a, diag_b))


Candidate = tuple[tuple[float, float, float, float], str, str, str, float, str]


@dataclass
class _WeaponObjectTrack:
    object_id: int
    bbox: tuple[float, float, float, float]
    last_seen_frame: int
    linked_track_id: int | None
    class_votes: deque[dict[str, float]]
    source_model: str


def _merge_candidate_clusters(
    items: list[Candidate],
    iou_thresh: float = 0.5,
    nested_overlap_thresh: float = 0.9,
) -> list[list[Candidate]]:
    """Cluster overlapping boxes without class gating, retaining class evidence for voting."""
    clusters: list[list[Candidate]] = []
    for candidate in sorted(items, key=lambda x: x[4], reverse=True):
        cluster = next(
            (
                group
                for group in clusters
                if _same_object_boxes(group[0][0], candidate[0], iou_thresh, nested_overlap_thresh)
            ),
            None,
        )
        if cluster is None:
            clusters.append([candidate])
        else:
            cluster.append(candidate)
    return clusters


def _nms_candidates(
    items: list[Candidate],
    iou_thresh: float = 0.5,
    nested_overlap_thresh: float = 0.9,
) -> list[Candidate]:
    """Class-agnostic NMS, including near-total containment of a smaller box."""
    return [
        group[0]
        for group in _merge_candidate_clusters(items, iou_thresh, nested_overlap_thresh)
    ]


def _vote_weapon_class(
    votes: list[dict[str, float]],
    ambiguity_margin: float,
) -> tuple[str, dict[str, float]]:
    totals: Counter[str] = Counter()
    for vote in votes:
        totals.update(vote)
    ranked = totals.most_common()
    if not ranked:
        return "unidentified weapon", {}
    if len(ranked) > 1 and (ranked[0][1] - ranked[1][1]) / max(ranked[0][1], 1e-6) <= ambiguity_margin:
        return "unidentified weapon", dict(totals)
    return ranked[0][0], dict(totals)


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
        self._frame_counts: dict[int, int] = {}
        self._next_object_ids: dict[int, int] = {}
        self._object_tracks: dict[int, dict[int, _WeaponObjectTrack]] = {}
        self._camera_session_ids: dict[int, str] = {}
        self._state_lock = threading.Lock()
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
        key = WEAPON_CLASS_ALIASES.get(key, key)
        if key in WEAPON_TAXONOMY:
            grp, length = WEAPON_TAXONOMY[key]
            return key, grp, length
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
                cw, ch = x2 - x1, y2 - y1
                if cw < 48 or ch < 48:
                    continue
                # Skip crops covering >75% of the full frame (already analyzed by full-frame pass)
                if (cw * ch) / max(1.0, float(fw * fh)) > 0.75:
                    continue
                cand = (x1, y1, x2, y2)
                if any(_box_iou(tuple(map(float, prev)), tuple(map(float, cand))) > 0.70 for prev in crops):
                    continue
                crops.append(cand)
        return crops

    def inspect_crop_for_weapon(
        self,
        frame: np.ndarray,
        bbox: tuple[float, float, float, float],
        min_conf: float = 0.12,
        padding_ratio: float = 0.35,
    ) -> tuple[str, str, str, float, tuple[float, float, float, float]] | None:
        """Run weapon model directly on an enlarged crop around a suspect object (e.g., 'cell phone' in hand).

        Returns best (class_name, group_type, length_class, confidence, mapped_bbox) or None.
        """
        model = self._model if self._model is not None else (self._proxy_yolo_model if self.coco_proxy_enabled else None)
        if model is None or frame is None or frame.size == 0:
            return None
        fh, fw = frame.shape[:2]
        x1, y1, x2, y2 = bbox
        bw, bh = max(1.0, x2 - x1), max(1.0, y2 - y1)
        pad_x = max(24.0, bw * padding_ratio)
        pad_y = max(24.0, bh * padding_ratio)
        cx1 = max(0, int(x1 - pad_x))
        cy1 = max(0, int(y1 - pad_y))
        cx2 = min(fw, int(x2 + pad_x))
        cy2 = min(fh, int(y2 + pad_y))
        if (cx2 - cx1) < 24 or (cy2 - cy1) < 24:
            return None
        crop = frame[cy1:cy2, cx1:cx2]
        try:
            results = model.predict(
                source=crop,
                conf=max(0.05, float(min_conf)),
                imgsz=self.imgsz,
                device=self.device,
                verbose=False,
            )
        except Exception:
            logger.exception("Weapon crop check failed")
            return None
        if not results or results[0].boxes is None:
            return None
        res = results[0]
        names = res.names or {}
        best: tuple[str, str, str, float, tuple[float, float, float, float]] | None = None
        is_proxy = self._model is None
        for box, conf, cls_id in zip(
            res.boxes.xyxy.cpu().numpy(),
            res.boxes.conf.cpu().numpy(),
            res.boxes.cls.cpu().numpy().astype(int),
        ):
            raw_cls = str(names.get(int(cls_id), ""))
            info = self._classify_weapon(raw_cls, is_proxy=is_proxy)
            if not info:
                continue
            cval = float(conf)
            if best is None or cval > best[3]:
                canonical, grp, length = info
                mb = (float(box[0]) + cx1, float(box[1]) + cy1, float(box[2]) + cx1, float(box[3]) + cy1)
                best = (canonical, grp, length, cval, mb)
        return best

    def _run_yolo_on_image(
        self,
        model: Any,
        image: np.ndarray,
        imgsz: int,
        offset_xy: tuple[int, int],
        is_proxy: bool,
        src_tag: str,
        raw_out: list[dict[str, Any]] | None = None,
    ) -> list[Candidate]:
        out: list[Candidate] = []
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
                if raw_out is not None:
                    raw_out.append({
                        "bbox": [round(v, 1) for v in bbox],
                        "class_name": raw_cls.strip().lower(),
                        "canonical_class": canonical,
                        "confidence": round(float(conf), 4),
                        "source": "hand_crop" if "hand_crop" in src_tag else "full_frame",
                        "model": src_tag,
                        "object_id": None,
                    })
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

    def detect(
        self,
        frame: np.ndarray,
        detections: list[Detection],
        tracks: list[TrackState],
        camera_id: int = 0,
        raw_out: list[dict[str, Any]] | None = None,
    ) -> list[WeaponCandidate]:
        raw_candidates: list[Candidate] = []
        raw_records = raw_out if raw_out is not None else []
        raw_start = len(raw_records)

        if self._model is not None:
            # 1. Full-frame pass
            raw_candidates.extend(
                self._run_yolo_on_image(
                    self._model, frame, self.imgsz, (0, 0), is_proxy=False,
                    src_tag="custom", raw_out=raw_records,
                )
            )
            # 2. Enlarged hand-crop passes
            for (cx1, cy1, cx2, cy2) in self._hand_crop_regions(frame, tracks):
                crop = frame[cy1:cy2, cx1:cx2]
                raw_candidates.extend(
                    self._run_yolo_on_image(
                        self._model, crop, self.hand_crop_imgsz, (cx1, cy1), is_proxy=False,
                        src_tag="custom_hand_crop", raw_out=raw_records,
                    )
                )
        elif self.coco_proxy_enabled:
            # 1. Reuse full-frame COCO detections already computed
            for d in detections:
                info = self._classify_weapon(d.class_name, is_proxy=True)
                if info and d.confidence >= self.confidence:
                    canonical, grp, length = info
                    raw_candidates.append((d.bbox, canonical, grp, length, d.confidence, "coco_proxy"))
                    raw_records.append({
                        "bbox": [round(v, 1) for v in d.bbox],
                        "class_name": d.class_name.strip().lower(),
                        "canonical_class": canonical,
                        "confidence": round(float(d.confidence), 4),
                        "source": "full_frame",
                        "model": "coco_proxy",
                        "object_id": None,
                    })
            # 2. Enlarged hand-crop pass using shared YOLO detector model (if provided)
            if self._proxy_yolo_model is not None:
                for (cx1, cy1, cx2, cy2) in self._hand_crop_regions(frame, tracks):
                    crop = frame[cy1:cy2, cx1:cx2]
                    raw_candidates.extend(
                        self._run_yolo_on_image(
                            self._proxy_yolo_model,
                            crop,
                            self.hand_crop_imgsz,
                            (cx1, cy1),
                            is_proxy=True,
                            src_tag="coco_proxy_hand_crop",
                            raw_out=raw_records,
                        )
                    )

        clusters = _merge_candidate_clusters(raw_candidates, iou_thresh=0.5)
        out: list[WeaponCandidate] = []
        observations: list[dict[str, Any]] = []
        for cluster in clusters:
            representative = cluster[0]
            scores: dict[str, float] = {}
            for item in cluster:
                scores[item[1]] = max(scores.get(item[1], 0.0), item[4])
            sources = sorted({item[5] for item in cluster})
            tid, hand = self._link_to_person(representative[0], tracks)
            observations.append({
                "bbox": representative[0],
                "scores": scores,
                "source_model": "+".join(sources),
                "linked_track_id": tid,
                "linked_hand": hand or "unlinked",
                "confidence": representative[4],
            })

        with self._state_lock:
            camera_session_id = self._camera_session_ids.setdefault(camera_id, uuid.uuid4().hex[:12])
            frame_index = self._frame_counts.get(camera_id, 0) + 1
            self._frame_counts[camera_id] = frame_index
            camera_tracks = self._object_tracks.setdefault(camera_id, {})
            for object_id, object_track in list(camera_tracks.items()):
                if frame_index - object_track.last_seen_frame > self.window_frames:
                    del camera_tracks[object_id]

            frame_h, frame_w = frame.shape[:2]
            max_dim = max(frame_h, frame_w)
            edges: list[tuple[float, int, int]] = []
            for obs_idx, obs in enumerate(observations):
                obox = obs["bbox"]
                ocx, ocy = (obox[0] + obox[2]) / 2, (obox[1] + obox[3]) / 2
                ow = max(1.0, obox[2] - obox[0])
                oh = max(1.0, obox[3] - obox[1])
                for object_id, object_track in camera_tracks.items():
                    if object_track.linked_track_id is not None and obs["linked_track_id"] is not None:
                        if object_track.linked_track_id != obs["linked_track_id"]:
                            continue
                    tbox = object_track.bbox
                    tcx, tcy = (tbox[0] + tbox[2]) / 2, (tbox[1] + tbox[3]) / 2
                    tw = max(1.0, tbox[2] - tbox[0])
                    th = max(1.0, tbox[3] - tbox[1])
                    distance = math.hypot(ocx - tcx, ocy - tcy)
                    gate = max(
                        48.0,
                        0.08 * max_dim,
                        min(1.5 * math.hypot(max(ow, tw), max(oh, th)), 0.2 * max_dim),
                    )
                    overlap = _box_iou(tbox, obox)
                    if overlap < 0.05 and distance > gate:
                        continue
                    score = overlap + 0.2 * max(0.0, 1.0 - distance / gate)
                    edges.append((score, obs_idx, object_id))

            assigned_obs: dict[int, int] = {}
            assigned_objects: set[int] = set()
            current_seen_objects: set[int] = set()
            for _, obs_idx, object_id in sorted(edges, reverse=True):
                if obs_idx not in assigned_obs and object_id not in assigned_objects:
                    assigned_obs[obs_idx] = object_id
                    assigned_objects.add(object_id)

            for obs_idx, obs in enumerate(observations):
                object_id = assigned_obs.get(obs_idx)
                if object_id is None:
                    object_id = self._next_object_ids.get(camera_id, 0) + 1
                    self._next_object_ids[camera_id] = object_id
                    camera_tracks[object_id] = _WeaponObjectTrack(
                        object_id=object_id,
                        bbox=obs["bbox"],
                        last_seen_frame=frame_index,
                        linked_track_id=obs["linked_track_id"],
                        class_votes=deque(maxlen=self.window_frames),
                        source_model=obs["source_model"],
                    )
                object_track = camera_tracks[object_id]
                object_track.bbox = obs["bbox"]
                object_track.last_seen_frame = frame_index
                object_track.linked_track_id = obs["linked_track_id"] or object_track.linked_track_id
                object_track.source_model = obs["source_model"]
                object_track.class_votes.append(obs["scores"])
                current_seen_objects.add(object_id)
                class_name, totals = _vote_weapon_class(
                    list(object_track.class_votes),
                    float(config_manager.get("models.weapons.ambiguity_margin", 0.15)),
                )
                hits = sum(bool(vote) for vote in object_track.class_votes)
                observation_count = max(1, hits)
                confidence = max(totals.values(), default=obs["confidence"]) / observation_count
                group_type, length_class = WEAPON_TAXONOMY.get(class_name, ("unknown", "unknown"))
                out.append(WeaponCandidate(
                    bbox=obs["bbox"],
                    class_name=class_name,
                    group_type=group_type,
                    length_class=length_class,
                    confidence=round(min(1.0, confidence), 4),
                    object_id=object_id,
                    object_key=f"{camera_session_id}:{camera_id}:{object_id}",
                    linked_track_id=obs["linked_track_id"],
                    linked_hand=obs["linked_hand"],
                    source_model=obs["source_model"],
                    consecutive_hits=hits,
                    window_size=self.window_frames,
                    class_scores={key: round(value, 4) for key, value in totals.items()},
                    review_required=class_name == "unidentified weapon",
                ))

            for object_id, object_track in camera_tracks.items():
                if object_id not in current_seen_objects:
                    object_track.class_votes.append({})

        for raw in raw_records[raw_start:]:
            raw_box = tuple(float(value) for value in raw["bbox"])
            matches = [
                weapon
                for weapon in out
                if raw["canonical_class"] in weapon.class_scores
                and _same_object_boxes(raw_box, weapon.bbox, 0.5, 0.9)
            ]
            if matches:
                raw["object_id"] = matches[0].object_id

        return out

    def reset_camera(self, camera_id: int, reset_ids: bool = False) -> None:
        with self._state_lock:
            self._object_tracks.pop(camera_id, None)
            self._frame_counts.pop(camera_id, None)
            if reset_ids:
                self._next_object_ids.pop(camera_id, None)
                self._camera_session_ids.pop(camera_id, None)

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
