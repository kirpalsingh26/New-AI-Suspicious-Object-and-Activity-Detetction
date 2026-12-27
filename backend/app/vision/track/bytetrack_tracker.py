from __future__ import annotations

import math
from dataclasses import dataclass, field

import lap
import numpy as np

from app.core.config import config_manager
from app.vision.base import BaseTracker
from app.vision.types import Detection, ModelHealth, TrackState


def _iou_matrix(boxes_a: np.ndarray, boxes_b: np.ndarray) -> np.ndarray:
    if len(boxes_a) == 0 or len(boxes_b) == 0:
        return np.zeros((len(boxes_a), len(boxes_b)), dtype=np.float32)
    xa1 = np.maximum(boxes_a[:, None, 0], boxes_b[None, :, 0])
    ya1 = np.maximum(boxes_a[:, None, 1], boxes_b[None, :, 1])
    xa2 = np.minimum(boxes_a[:, None, 2], boxes_b[None, :, 2])
    ya2 = np.minimum(boxes_a[:, None, 3], boxes_b[None, :, 3])
    inter = np.maximum(0.0, xa2 - xa1) * np.maximum(0.0, ya2 - ya1)
    area_a = np.maximum(0.0, boxes_a[:, 2] - boxes_a[:, 0]) * np.maximum(0.0, boxes_a[:, 3] - boxes_a[:, 1])
    area_b = np.maximum(0.0, boxes_b[:, 2] - boxes_b[:, 0]) * np.maximum(0.0, boxes_b[:, 3] - boxes_b[:, 1])
    union = area_a[:, None] + area_b[None, :] - inter
    return np.where(union > 0, inter / union, 0.0).astype(np.float32)


def _linear_assign(cost_matrix: np.ndarray, thresh: float) -> tuple[list[tuple[int, int]], list[int], list[int]]:
    if cost_matrix.size == 0:
        return [], list(range(cost_matrix.shape[0])), list(range(cost_matrix.shape[1]))
    _, x, y = lap.lapjv(cost_matrix, extend_cost=True, cost_limit=thresh)
    matches: list[tuple[int, int]] = []
    unmatched_a: list[int] = []
    for i, j in enumerate(x):
        if j >= 0:
            matches.append((i, int(j)))
        else:
            unmatched_a.append(i)
    unmatched_b = [j for j, i in enumerate(y) if i < 0]
    return matches, unmatched_a, unmatched_b


@dataclass
class _Tracklet:
    track_id: int
    class_name: str
    bbox: tuple[float, float, float, float]
    confidence: float
    first_seen: float
    last_seen: float
    missed_frames: int = 0
    trajectory: list[tuple[float, float, float]] = field(default_factory=list)
    velocity: tuple[float, float] = (0.0, 0.0)
    speed_hps: float = 0.0
    direction_deg: float = 0.0


class ByteTrackTracker(BaseTracker):
    """Two-stage ByteTrack association (high-conf then low-conf) using LAPJV linear assignment."""

    def __init__(self, track_thresh: float | None = None, track_buffer: int | None = None, match_thresh: float | None = None) -> None:
        cfg = config_manager.get("models.tracker", {}) or {}
        self.track_thresh = float(track_thresh if track_thresh is not None else cfg.get("track_thresh", 0.35))
        self.low_thresh = max(0.1, self.track_thresh * 0.4)
        self.track_buffer = int(track_buffer if track_buffer is not None else cfg.get("track_buffer", 30))
        self.match_thresh = float(match_thresh if match_thresh is not None else cfg.get("match_thresh", 0.8))
        self._next_id = 1
        self._tracklets: dict[int, _Tracklet] = {}

    def _predict_bbox(self, tr: _Tracklet) -> list[float]:
        x1, y1, x2, y2 = tr.bbox
        vx, vy = tr.velocity
        return [x1 + vx, y1 + vy, x2 + vx, y2 + vy]

    def _update_tracklet(self, tr: _Tracklet, det: Detection, timestamp: float) -> None:
        old_cx = (tr.bbox[0] + tr.bbox[2]) * 0.5
        old_cy = (tr.bbox[1] + tr.bbox[3]) * 0.5
        new_cx = (det.bbox[0] + det.bbox[2]) * 0.5
        new_cy = (det.bbox[1] + det.bbox[3]) * 0.5

        dt = max(1e-3, timestamp - tr.last_seen)
        # Smooth velocity estimate in px/frame for prediction
        inst_vx = new_cx - old_cx
        inst_vy = new_cy - old_cy
        tr.velocity = (0.6 * inst_vx + 0.4 * tr.velocity[0], 0.6 * inst_vy + 0.4 * tr.velocity[1])

        h = max(1.0, det.bbox[3] - det.bbox[1])
        dist = math.hypot(inst_vx, inst_vy)
        speed_hps = (dist / h) / dt
        tr.speed_hps = round(min(20.0, 0.5 * speed_hps + 0.5 * tr.speed_hps), 3)
        if dist > 1.5:
            tr.direction_deg = round(math.degrees(math.atan2(inst_vy, inst_vx)), 1)

        tr.bbox = det.bbox
        tr.confidence = det.confidence
        tr.class_name = det.class_name
        tr.last_seen = timestamp
        tr.missed_frames = 0
        foot_x = (det.bbox[0] + det.bbox[2]) * 0.5
        foot_y = det.bbox[3]
        tr.trajectory.append((round(foot_x, 1), round(foot_y, 1), timestamp))
        if len(tr.trajectory) > 120:
            tr.trajectory = tr.trajectory[-120:]

    def update(self, frame: np.ndarray, detections: list[Detection], timestamp: float) -> list[TrackState]:
        high_dets = [d for d in detections if d.confidence >= self.track_thresh]
        low_dets = [d for d in detections if self.low_thresh <= d.confidence < self.track_thresh]

        active_ids = list(self._tracklets.keys())
        matched_tracks: set[int] = set()
        matched_high: set[int] = set()

        # Stage 1: match existing tracklets with high-confidence detections
        if active_ids and high_dets:
            pred_boxes = np.array([self._predict_bbox(self._tracklets[tid]) for tid in active_ids], dtype=np.float32)
            det_boxes = np.array([list(d.bbox) for d in high_dets], dtype=np.float32)
            iou = _iou_matrix(pred_boxes, det_boxes)
            # Class mismatch penalty so person doesn't swap ID with backpack/car
            for i, tid in enumerate(active_ids):
                t_cls = self._tracklets[tid].class_name
                for j, d in enumerate(high_dets):
                    if d.class_name != t_cls:
                        iou[i, j] *= 0.2
            cost = 1.0 - iou
            matches, unmatched_a, _ = _linear_assign(cost, self.match_thresh)
            for i, j in matches:
                tid = active_ids[i]
                det = high_dets[j]
                det.track_id = tid
                self._update_tracklet(self._tracklets[tid], det, timestamp)
                matched_tracks.add(tid)
                matched_high.add(j)
            remaining_ids = [active_ids[i] for i in unmatched_a]
        else:
            remaining_ids = active_ids

        # Stage 2: match remaining tracklets with low-confidence detections
        if remaining_ids and low_dets:
            pred_boxes = np.array([self._predict_bbox(self._tracklets[tid]) for tid in remaining_ids], dtype=np.float32)
            det_boxes = np.array([list(d.bbox) for d in low_dets], dtype=np.float32)
            iou = _iou_matrix(pred_boxes, det_boxes)
            cost = 1.0 - iou
            matches, _, _ = _linear_assign(cost, 0.7)
            for i, j in matches:
                tid = remaining_ids[i]
                det = low_dets[j]
                det.track_id = tid
                self._update_tracklet(self._tracklets[tid], det, timestamp)
                matched_tracks.add(tid)

        # Spawn new tracks from unmatched high-confidence detections
        for j, det in enumerate(high_dets):
            if j in matched_high:
                continue
            tid = self._next_id
            self._next_id += 1
            det.track_id = tid
            foot_x = (det.bbox[0] + det.bbox[2]) * 0.5
            foot_y = det.bbox[3]
            self._tracklets[tid] = _Tracklet(
                track_id=tid,
                class_name=det.class_name,
                bbox=det.bbox,
                confidence=det.confidence,
                first_seen=timestamp,
                last_seen=timestamp,
                trajectory=[(round(foot_x, 1), round(foot_y, 1), timestamp)],
            )
            matched_tracks.add(tid)

        # Age unmatched tracks and prune stale ones
        stale_ids: list[int] = []
        for tid, tr in self._tracklets.items():
            if tid not in matched_tracks:
                tr.missed_frames += 1
                if tr.missed_frames > self.track_buffer:
                    stale_ids.append(tid)
        for tid in stale_ids:
            del self._tracklets[tid]

        # Build output TrackState list for currently matched tracks
        out: list[TrackState] = []
        for tid in sorted(matched_tracks):
            tr = self._tracklets[tid]
            x1, y1, x2, y2 = tr.bbox
            entry_dir = None
            if len(tr.trajectory) >= 2:
                dx = tr.trajectory[-1][0] - tr.trajectory[0][0]
                dy = tr.trajectory[-1][1] - tr.trajectory[0][1]
                if abs(dx) > abs(dy) and abs(dx) > 20:
                    entry_dir = "left->right" if dx > 0 else "right->left"
                elif abs(dy) > 20:
                    entry_dir = "top->bottom" if dy > 0 else "bottom->top"
            out.append(
                TrackState(
                    track_id=tr.track_id,
                    class_name=tr.class_name,
                    bbox=tr.bbox,
                    confidence=tr.confidence,
                    foot_point=((x1 + x2) * 0.5, y2),
                    center=((x1 + x2) * 0.5, (y1 + y2) * 0.5),
                    height_px=max(1.0, y2 - y1),
                    first_seen=tr.first_seen,
                    last_seen=tr.last_seen,
                    speed_hps=tr.speed_hps,
                    direction_deg=tr.direction_deg,
                    trajectory=list(tr.trajectory[-30:]),
                    entry_direction=entry_dir,
                )
            )
        return out

    def health(self) -> ModelHealth:
        return ModelHealth(
            model_key="tracker",
            provider="bytetrack",
            version="lapjv-2stage",
            file_path=None,
            status="ready",
            details=f"Active tracks: {len(self._tracklets)} | buffer: {self.track_buffer}",
            metrics={"track_thresh": self.track_thresh, "match_thresh": self.match_thresh},
        )
