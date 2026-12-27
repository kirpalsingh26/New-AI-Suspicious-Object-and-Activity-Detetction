"""Physical weapon grouping across frames, crops, and dropped track IDs.

Ensures ONE entry per physical weapon in live reports, PDF/CSV exports,
checkpoints, and alerts:
- Never groups by label or holder alone.
- Joins detections across frames and crops using box overlap / proximity + time.
- Two weapons visible simultaneously (same frame / overlapping timestamp with
  non-overlapping boxes) always remain separate entries.
- Merges 'unlinked' and 'holder #N' detections of the same physical object and
  retains the known holder.
- Picks one class per physical weapon via confidence-weighted votes across the
  whole track; close votes are reported as 'unidentified weapon - review'.
"""
from __future__ import annotations

import math
import re
from collections import Counter
from dataclasses import dataclass, field
from typing import Any

UNIDENTIFIED_LABEL = "unidentified weapon - review"

_POSSIBLE_WRAP_RE = re.compile(r"^possible\s+weapon\s*\(([^)]+)\)\s*$", re.IGNORECASE)
_FIREARM_TOKENS = ("handgun", "long_gun", "gun", "pistol", "revolver", "rifle", "shotgun", "firearm")


def canonicalize_weapon_label(raw: str | None) -> str:
    text = (raw or "").strip()
    m = _POSSIBLE_WRAP_RE.match(text)
    if m:
        text = m.group(1).strip()
    low = text.lower()
    if low in {"gun", "pistol", "revolver"}:
        return "handgun"
    return low or "unknown"


def is_firearm_class(label: str | None) -> bool:
    low = canonicalize_weapon_label(label)
    return any(tok in low for tok in _FIREARM_TOKENS)


def _valid_bbox(b: Any) -> tuple[float, float, float, float] | None:
    if not b or len(b) != 4:
        return None
    try:
        x1, y1, x2, y2 = (float(b[0]), float(b[1]), float(b[2]), float(b[3]))
    except (TypeError, ValueError):
        return None
    if x2 <= x1 or y2 <= y1:
        return None
    return (x1, y1, x2, y2)


def bbox_iou(b1: tuple[float, float, float, float], b2: tuple[float, float, float, float]) -> float:
    ix1 = max(b1[0], b2[0])
    iy1 = max(b1[1], b2[1])
    ix2 = min(b1[2], b2[2])
    iy2 = min(b1[3], b2[3])
    iw = max(0.0, ix2 - ix1)
    ih = max(0.0, iy2 - iy1)
    inter = iw * ih
    if inter <= 0.0:
        return 0.0
    a1 = (b1[2] - b1[0]) * (b1[3] - b1[1])
    a2 = (b2[2] - b2[0]) * (b2[3] - b2[1])
    union = a1 + a2 - inter
    return inter / union if union > 0.0 else 0.0


def bbox_containment(b1: tuple[float, float, float, float], b2: tuple[float, float, float, float]) -> float:
    ix1 = max(b1[0], b2[0])
    iy1 = max(b1[1], b2[1])
    ix2 = min(b1[2], b2[2])
    iy2 = min(b1[3], b2[3])
    iw = max(0.0, ix2 - ix1)
    ih = max(0.0, iy2 - iy1)
    inter = iw * ih
    if inter <= 0.0:
        return 0.0
    a1 = (b1[2] - b1[0]) * (b1[3] - b1[1])
    a2 = (b2[2] - b2[0]) * (b2[3] - b2[1])
    return inter / max(1e-6, min(a1, a2))


def bbox_center_dist_norm(b1: tuple[float, float, float, float], b2: tuple[float, float, float, float]) -> float:
    cx1, cy1 = (b1[0] + b1[2]) * 0.5, (b1[1] + b1[3]) * 0.5
    cx2, cy2 = (b2[0] + b2[2]) * 0.5, (b2[1] + b2[3]) * 0.5
    d1 = math.hypot(b1[2] - b1[0], b1[3] - b1[1])
    d2 = math.hypot(b2[2] - b2[0], b2[3] - b2[1])
    return math.hypot(cx1 - cx2, cy1 - cy2) / max(1.0, max(d1, d2))


def _fmt_mmss(sec: float | None) -> str:
    if sec is None or sec < 0:
        return "—"
    m = int(sec // 60)
    s = sec - m * 60
    return f"{m:02d}:{s:04.1f}"


@dataclass
class PhysicalWeaponEpisode:
    group_id: int
    first_seen_ts: float
    last_seen_ts: float
    first_seen_s: float | None = None
    last_seen_s: float | None = None
    last_frame_idx: int | None = None
    last_bbox: tuple[float, float, float, float] | None = None
    vote_totals: dict[str, float] = field(default_factory=dict)
    best_conf_by_class: dict[str, float] = field(default_factory=dict)
    holder_votes: Counter[int] = field(default_factory=Counter)
    holder_weights: dict[int, float] = field(default_factory=dict)
    detections_count: int = 0
    object_ids: set[int] = field(default_factory=set)
    object_keys: set[str] = field(default_factory=set)
    source_models: set[str] = field(default_factory=set)

    def add_detection(
        self,
        *,
        class_name: str,
        confidence: float,
        timestamp: float,
        media_time_s: float | None = None,
        frame_index: int | None = None,
        bbox: tuple[float, float, float, float] | None = None,
        holder_id: int | None = None,
        object_id: int | None = None,
        object_key: str | None = None,
        source_model: str | None = None,
    ) -> None:
        cls = canonicalize_weapon_label(class_name)
        conf = max(0.0, float(confidence))

        if timestamp < self.first_seen_ts:
            self.first_seen_ts = timestamp
        if timestamp >= self.last_seen_ts:
            self.last_seen_ts = timestamp

        if media_time_s is not None:
            mt = float(media_time_s)
            if self.first_seen_s is None or mt < self.first_seen_s:
                self.first_seen_s = mt
            if self.last_seen_s is None or mt >= self.last_seen_s:
                self.last_seen_s = mt

        if frame_index is not None:
            self.last_frame_idx = frame_index
        if bbox is not None:
            self.last_bbox = bbox

        # Never treat the close-vote sentinel itself as a class vote
        if cls != UNIDENTIFIED_LABEL:
            self.vote_totals[cls] = self.vote_totals.get(cls, 0.0) + max(0.01, conf)
            if conf > self.best_conf_by_class.get(cls, 0.0):
                self.best_conf_by_class[cls] = conf

        # Keep known holder when merging 'unlinked' (None) with 'holder #N'
        if holder_id is not None:
            hid = int(holder_id)
            self.holder_votes[hid] += 1
            self.holder_weights[hid] = self.holder_weights.get(hid, 0.0) + max(0.01, conf)

        if object_id is not None:
            self.object_ids.add(int(object_id))
        if object_key:
            self.object_keys.add(str(object_key))
        if source_model:
            self.source_models.add(str(source_model))

        self.detections_count += 1

    def winner(self, close_margin_ratio: float = 0.25) -> tuple[str, bool, float]:
        """Return (label, review_required, best_confidence)."""
        if not self.vote_totals:
            return (UNIDENTIFIED_LABEL, True, 0.0)
        ranked = sorted(self.vote_totals.items(), key=lambda kv: kv[1], reverse=True)
        top_cls, top_score = ranked[0]
        if len(ranked) >= 2:
            second_cls, second_score = ranked[1]
            # Close vote between two different weapon types -> flag for review
            if top_score > 0 and ((top_score - second_score) / top_score) < close_margin_ratio:
                top_conf = max(
                    self.best_conf_by_class.get(top_cls, 0.0),
                    self.best_conf_by_class.get(second_cls, 0.0),
                )
                return (UNIDENTIFIED_LABEL, True, round(top_conf, 3))
        return (top_cls, False, round(self.best_conf_by_class.get(top_cls, 0.0), 3))

    def best_holder_id(self) -> int | None:
        if not self.holder_weights:
            return None
        return max(
            self.holder_weights.keys(),
            key=lambda hid: (self.holder_votes.get(hid, 0), self.holder_weights.get(hid, 0.0)),
        )

    def severity(self, close_margin_ratio: float = 0.25) -> str:
        label, review_required, _ = self.winner(close_margin_ratio)
        if is_firearm_class(label):
            return "critical"
        if review_required:
            ranked = sorted(self.vote_totals.items(), key=lambda kv: kv[1], reverse=True)[:2]
            if any(is_firearm_class(cls) for cls, _ in ranked):
                return "critical"
        return "high"

    def to_dict(self, close_margin_ratio: float = 0.25) -> dict[str, Any]:
        label, review_required, best_conf = self.winner(close_margin_ratio)
        holder_id = self.best_holder_id()
        holder_label = f"holder #{holder_id}" if holder_id is not None else "unlinked"
        if self.first_seen_s is not None and self.last_seen_s is not None:
            if abs(self.last_seen_s - self.first_seen_s) < 0.05:
                seen_range = _fmt_mmss(self.first_seen_s)
            else:
                seen_range = f"{_fmt_mmss(self.first_seen_s)}–{_fmt_mmss(self.last_seen_s)}"
            display = f"{label} · {holder_label} · {seen_range} · {best_conf:.0%}"
        else:
            display = f"{label} · {holder_label} · {best_conf:.0%}"
        return {
            "group_id": self.group_id,
            "type": label,
            "holder_id": holder_id,
            "holder_label": holder_label,
            "first_seen_s": round(self.first_seen_s, 2) if self.first_seen_s is not None else None,
            "last_seen_s": round(self.last_seen_s, 2) if self.last_seen_s is not None else None,
            "first_seen_ts": self.first_seen_ts,
            "last_seen_ts": self.last_seen_ts,
            "best_confidence": best_conf,
            "detections_count": self.detections_count,
            "review_required": review_required,
            "severity": self.severity(close_margin_ratio),
            "vote_totals": {k: round(v, 3) for k, v in sorted(self.vote_totals.items(), key=lambda kv: -kv[1])},
            "display_text": display,
        }


class WeaponEpisodeTracker:
    """Maintains one PhysicalWeaponEpisode per real-world weapon across frames and crops."""

    def __init__(
        self,
        max_gap_s: float = 5.0,
        iou_thresh: float = 0.15,
        containment_thresh: float = 0.45,
        center_dist_thresh: float = 1.6,
        close_margin_ratio: float = 0.25,
    ) -> None:
        self.max_gap_s = max_gap_s
        self.iou_thresh = iou_thresh
        self.containment_thresh = containment_thresh
        self.center_dist_thresh = center_dist_thresh
        self.close_margin_ratio = close_margin_ratio
        self.episodes: list[PhysicalWeaponEpisode] = []
        self._next_id = 1

    def reset(self) -> None:
        self.episodes.clear()
        self._next_id = 1

    def _time_gap(
        self,
        ep: PhysicalWeaponEpisode,
        timestamp: float,
        media_time_s: float | None,
    ) -> float:
        if media_time_s is not None and ep.first_seen_s is not None and ep.last_seen_s is not None:
            mt = float(media_time_s)
            if ep.first_seen_s <= mt <= ep.last_seen_s:
                return 0.0
            return min(abs(mt - ep.first_seen_s), abs(mt - ep.last_seen_s))
        return abs(float(timestamp) - ep.last_seen_ts)

    def _spatial_score(
        self,
        ep: PhysicalWeaponEpisode,
        bbox: tuple[float, float, float, float] | None,
        holder_id: int | None,
        object_id: int | None,
        object_key: str | None,
    ) -> float | None:
        """Return match score (>0) if detection can join episode, or None if not."""
        if bbox is not None and ep.last_bbox is not None:
            iou = bbox_iou(ep.last_bbox, bbox)
            contain = bbox_containment(ep.last_bbox, bbox)
            dist = bbox_center_dist_norm(ep.last_bbox, bbox)
            if iou >= self.iou_thresh or contain >= self.containment_thresh or dist <= self.center_dist_thresh:
                return iou * 2.0 + contain * 1.0 + max(0.0, self.center_dist_thresh - dist)
            return None

        # Fallback only when bounding box is unavailable (e.g. legacy DB rows)
        if object_key and object_key in ep.object_keys:
            return 1.5
        if object_id is not None and int(object_id) in ep.object_ids:
            return 1.2
        ep_holder = ep.best_holder_id()
        if holder_id is not None and ep_holder is not None and int(holder_id) == ep_holder:
            return 0.6
        return None

    def update(
        self,
        weapons: list[Any],
        *,
        timestamp: float,
        media_time_s: float | None = None,
        frame_index: int | None = None,
    ) -> dict[int, PhysicalWeaponEpisode]:
        """Match detections from ONE frame against episodes. Returns {id(wp): episode}.

        1-to-1 greedy assignment per frame ensures two real weapons visible at
        once NEVER merge into one entry.
        """
        assigned_ep_ids: set[int] = set()
        result: dict[int, PhysicalWeaponEpisode] = {}

        for wp in weapons:
            bbox = _valid_bbox(getattr(wp, "bbox", None))
            holder_id = getattr(wp, "linked_track_id", None)
            object_id = getattr(wp, "object_id", None)
            object_key = getattr(wp, "object_key", None)
            class_name = str(getattr(wp, "class_name", "unknown"))
            confidence = float(getattr(wp, "confidence", 0.0))
            source_model = getattr(wp, "source_model", None)

            best_ep: PhysicalWeaponEpisode | None = None
            best_score = -1.0
            for ep in self.episodes:
                if self._time_gap(ep, timestamp, media_time_s) > self.max_gap_s:
                    continue
                # Two detections WITH bounding boxes in the same frame stay separate
                # UNLESS their boxes strongly overlap (dual-class or crop duplicate on
                # the exact same physical object).
                if ep.group_id in assigned_ep_ids and bbox is not None:
                    if ep.last_bbox is None:
                        continue
                    same_frame_iou = bbox_iou(ep.last_bbox, bbox)
                    same_frame_contain = bbox_containment(ep.last_bbox, bbox)
                    if same_frame_iou < 0.35 and same_frame_contain < 0.50:
                        continue
                score = self._spatial_score(ep, bbox, holder_id, object_id, object_key)
                if score is not None and score > best_score:
                    best_score = score
                    best_ep = ep

            if best_ep is None:
                best_ep = PhysicalWeaponEpisode(
                    group_id=self._next_id,
                    first_seen_ts=timestamp,
                    last_seen_ts=timestamp,
                    first_seen_s=float(media_time_s) if media_time_s is not None else None,
                    last_seen_s=float(media_time_s) if media_time_s is not None else None,
                )
                self._next_id += 1
                self.episodes.append(best_ep)

            best_ep.add_detection(
                class_name=class_name,
                confidence=confidence,
                timestamp=timestamp,
                media_time_s=media_time_s,
                frame_index=frame_index,
                bbox=bbox,
                holder_id=holder_id,
                object_id=object_id,
                object_key=object_key,
                source_model=source_model,
            )
            assigned_ep_ids.add(best_ep.group_id)
            result[id(wp)] = best_ep

        return result

    def snapshot(self, min_detections: int = 1) -> list[dict[str, Any]]:
        eps = [ep for ep in self.episodes if ep.detections_count >= min_detections]
        if not eps and self.episodes:
            # Never hide all detections if every single episode was a 1-frame hit
            eps = list(self.episodes)
        return [ep.to_dict(self.close_margin_ratio) for ep in eps]


def group_weapon_detections(
    items: list[dict[str, Any]],
    *,
    max_gap_s: float = 5.0,
    close_margin_ratio: float = 0.25,
) -> list[dict[str, Any]]:
    """Batch-group weapon detection dicts into ONE summary dict per physical weapon.

    Each item may contain:
      class_name, confidence, bbox, holder_id, timestamp, media_time_s,
      frame_index, object_id, object_key, source_model
    """
    if not items:
        return []

    def _sort_key(x: dict[str, Any]) -> tuple[float, float]:
        mt = x.get("media_time_s")
        ts = float(x.get("timestamp") or 0.0)
        return (float(mt) if mt is not None else ts, ts)

    ordered = sorted(items, key=_sort_key)
    tracker = WeaponEpisodeTracker(max_gap_s=max_gap_s, close_margin_ratio=close_margin_ratio)

    # Group items that occurred in the exact same frame / simultaneous timestamp
    buckets: list[list[dict[str, Any]]] = []
    for item in ordered:
        fidx = item.get("frame_index")
        mt = item.get("media_time_s")
        ts = float(item.get("timestamp") or 0.0)
        if not buckets:
            buckets.append([item])
            continue
        prev = buckets[-1][0]
        same_frame = fidx is not None and prev.get("frame_index") == fidx
        same_time = (
            mt is not None
            and prev.get("media_time_s") is not None
            and abs(float(mt) - float(prev["media_time_s"])) < 0.08
        ) or (
            mt is None
            and prev.get("media_time_s") is None
            and abs(ts - float(prev.get("timestamp") or 0.0)) < 0.08
        )
        if same_frame or same_time:
            buckets[-1].append(item)
        else:
            buckets.append([item])

    class _ItemWrap:
        def __init__(self, d: dict[str, Any]) -> None:
            self.bbox = d.get("bbox")
            self.linked_track_id = d.get("holder_id")
            self.object_id = d.get("object_id")
            self.object_key = d.get("object_key")
            self.class_name = d.get("class_name", "unknown")
            self.confidence = float(d.get("confidence") or 0.0)
            self.source_model = d.get("source_model")

    for bucket in buckets:
        lead = bucket[0]
        tracker.update(
            [_ItemWrap(d) for d in bucket],
            timestamp=float(lead.get("timestamp") or 0.0),
            media_time_s=lead.get("media_time_s"),
            frame_index=lead.get("frame_index"),
        )

    return tracker.snapshot()
