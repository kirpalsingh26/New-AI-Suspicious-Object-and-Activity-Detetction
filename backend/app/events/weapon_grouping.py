"""One weapon per person consolidation across frames, crops, and track ID changes.

Rules:
1. For each person, sum confidence of each weapon type over the whole video
   (or the last 3 seconds in live mode, with hysteresis so labels don't flip
   frame by frame). The highest total wins:
     - handgun / long_gun / pistol / rifle / shotgun / firearm -> "Gun"
     - knife / blade / dagger / machete / sword -> "Knife"
     - scissors -> "Scissors", bat -> "Bat", stick/rod -> "Stick/Rod", axe -> "Axe"
2. Close totals (< 15% margin) -> "Weapon - needs review".
3. Two weapons for the same person are shown ONLY if two separate,
   non-overlapping objects in DIFFERENT hands (Left vs Right) are clearly
   visible together for at least 10 frames.
4. "unlinked" detections overlapping a person's weapon object, and track ID
   changes overlapping the same object, merge into the same person group.
5. Winning label replaces losing label in video box, alerts, checkpoints,
   timeline, report, PDF, and CSV. Losing labels remain only in the raw debug list.
"""
from __future__ import annotations

import math
import re
from collections import Counter
from dataclasses import dataclass, field
from typing import Any

REVIEW_LABEL = "Weapon - needs review"
# Backwards-compat alias for any imports
UNIDENTIFIED_LABEL = REVIEW_LABEL

_POSSIBLE_WRAP_RE = re.compile(r"^possible\s+weapon\s*\(([^)]+)\)\s*$", re.IGNORECASE)
_FIREARM_TOKENS = ("handgun", "long_gun", "gun", "pistol", "revolver", "rifle", "shotgun", "firearm")
_KNIFE_TOKENS = ("knife", "blade", "dagger", "sword", "machete")


def canonicalize_weapon_label(raw: str | None) -> str:
    """Map raw detector labels to display weapon types ('Gun', 'Knife', ...)."""
    text = (raw or "").strip()
    m = _POSSIBLE_WRAP_RE.match(text)
    if m:
        text = m.group(1).strip()
    low = text.lower()
    if not low or "needs review" in low or "unidentified" in low or "unknown" in low:
        return REVIEW_LABEL
    if any(tok in low for tok in _FIREARM_TOKENS):
        return "Gun"
    if any(tok in low for tok in _KNIFE_TOKENS):
        return "Knife"
    if "scissor" in low:
        return "Scissors"
    if any(tok in low for tok in ("bat", "club")):
        return "Bat"
    if any(tok in low for tok in ("stick", "rod")):
        return "Stick/Rod"
    if "axe" in low:
        return "Axe"
    return text.title()


def is_firearm_class(label: str | None) -> bool:
    return canonicalize_weapon_label(label) == "Gun"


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
    ix1, iy1 = max(b1[0], b2[0]), max(b1[1], b2[1])
    ix2, iy2 = min(b1[2], b2[2]), min(b1[3], b2[3])
    iw, ih = max(0.0, ix2 - ix1), max(0.0, iy2 - iy1)
    inter = iw * ih
    if inter <= 0.0:
        return 0.0
    a1 = (b1[2] - b1[0]) * (b1[3] - b1[1])
    a2 = (b2[2] - b2[0]) * (b2[3] - b2[1])
    union = a1 + a2 - inter
    return inter / union if union > 0.0 else 0.0


def bbox_containment(b1: tuple[float, float, float, float], b2: tuple[float, float, float, float]) -> float:
    ix1, iy1 = max(b1[0], b2[0]), max(b1[1], b2[1])
    ix2, iy2 = min(b1[2], b2[2]), min(b1[3], b2[3])
    iw, ih = max(0.0, ix2 - ix1), max(0.0, iy2 - iy1)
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


def _norm_hand(hand: str | None) -> str | None:
    if not hand:
        return None
    low = hand.strip().lower()
    if "left" in low:
        return "Left"
    if "right" in low:
        return "Right"
    return None


def _fmt_mmss(sec: float | None) -> str:
    if sec is None or sec < 0:
        return "—"
    m = int(sec // 60)
    s = sec - m * 60
    return f"{m:02d}:{s:04.1f}"


@dataclass
class _Observation:
    timestamp: float
    media_time_s: float | None
    weapon_type: str
    confidence: float
    holder_id: int | None
    hand: str | None
    bbox: tuple[float, float, float, float] | None


@dataclass
class PhysicalWeaponEpisode:
    group_id: int
    first_seen_ts: float
    last_seen_ts: float
    first_seen_s: float | None = None
    last_seen_s: float | None = None
    last_frame_idx: int | None = None
    last_bbox: tuple[float, float, float, float] | None = None
    last_hand: str | None = None
    vote_totals: dict[str, float] = field(default_factory=dict)
    best_conf_by_class: dict[str, float] = field(default_factory=dict)
    holder_votes: Counter[int] = field(default_factory=Counter)
    holder_weights: dict[int, float] = field(default_factory=dict)
    hand_votes: Counter[str] = field(default_factory=Counter)
    detections_count: int = 0
    object_ids: set[int] = field(default_factory=set)
    object_keys: set[str] = field(default_factory=set)
    observations: list[_Observation] = field(default_factory=list)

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
        hand: str | None = None,
        object_id: int | None = None,
        object_key: str | None = None,
    ) -> None:
        wtype = canonicalize_weapon_label(class_name)
        conf = max(0.0, float(confidence))
        nhand = _norm_hand(hand)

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
        if nhand is not None:
            self.last_hand = nhand
            self.hand_votes[nhand] += 1

        if wtype != REVIEW_LABEL:
            self.vote_totals[wtype] = self.vote_totals.get(wtype, 0.0) + max(0.01, conf)
            if conf > self.best_conf_by_class.get(wtype, 0.0):
                self.best_conf_by_class[wtype] = conf

        if holder_id is not None:
            hid = int(holder_id)
            self.holder_votes[hid] += 1
            self.holder_weights[hid] = self.holder_weights.get(hid, 0.0) + max(0.01, conf)

        if object_id is not None:
            self.object_ids.add(int(object_id))
        if object_key:
            self.object_keys.add(str(object_key))

        self.observations.append(
            _Observation(
                timestamp=timestamp,
                media_time_s=float(media_time_s) if media_time_s is not None else None,
                weapon_type=wtype,
                confidence=conf,
                holder_id=int(holder_id) if holder_id is not None else None,
                hand=nhand,
                bbox=bbox,
            )
        )
        self.detections_count += 1

    def best_holder_id(self) -> int | None:
        if not self.holder_weights:
            return None
        return max(
            self.holder_weights.keys(),
            key=lambda hid: (self.holder_votes.get(hid, 0), self.holder_weights.get(hid, 0.0)),
        )

    def best_hand(self) -> str | None:
        if not self.hand_votes:
            return None
        return self.hand_votes.most_common(1)[0][0]


def _pick_winner(
    vote_totals: dict[str, float],
    best_conf_by_class: dict[str, float],
    close_margin_ratio: float = 0.15,
    prev_label: str | None = None,
    hysteresis_ratio: float = 0.15,
) -> tuple[str, bool, float, str]:
    """Return (label, review_required, best_confidence, severity)."""
    if not vote_totals:
        return (REVIEW_LABEL, True, 0.0, "high")
    ranked = sorted(vote_totals.items(), key=lambda kv: kv[1], reverse=True)
    top_cls, top_score = ranked[0]
    best_conf = round(best_conf_by_class.get(top_cls, 0.0), 3)

    if len(ranked) >= 2:
        second_cls, second_score = ranked[1]
        margin = (top_score - second_score) / max(1e-6, top_score)
        if margin < close_margin_ratio:
            top_conf = max(
                best_conf_by_class.get(top_cls, 0.0),
                best_conf_by_class.get(second_cls, 0.0),
            )
            sev = "critical" if (top_cls == "Gun" or second_cls == "Gun") else "high"
            return (REVIEW_LABEL, True, round(top_conf, 3), sev)

    # Live hysteresis: don't flip label frame-by-frame if previous label is still close
    if prev_label and prev_label != top_cls and prev_label in vote_totals:
        prev_score = vote_totals[prev_label]
        if (top_score - prev_score) / max(1e-6, top_score) < hysteresis_ratio:
            return (
                prev_label,
                False,
                round(best_conf_by_class.get(prev_label, best_conf), 3),
                "critical" if prev_label == "Gun" else "high",
            )

    sev = "critical" if top_cls == "Gun" else "high"
    return (top_cls, False, best_conf, sev)


def _format_entry(
    group_id: int,
    label: str,
    holder_id: int | None,
    first_seen_s: float | None,
    last_seen_s: float | None,
    first_seen_ts: float,
    last_seen_ts: float,
    best_conf: float,
    detections_count: int,
    review_required: bool,
    severity: str,
    vote_totals: dict[str, float],
    hand: str | None = None,
) -> dict[str, Any]:
    holder_label = f"holder #{holder_id}" if holder_id is not None else "unlinked"
    if first_seen_s is not None and last_seen_s is not None:
        seen_range = (
            _fmt_mmss(first_seen_s)
            if abs(last_seen_s - first_seen_s) < 0.05
            else f"{_fmt_mmss(first_seen_s)}–{_fmt_mmss(last_seen_s)}"
        )
        display = f"{label} · {holder_label} · {seen_range} · {best_conf:.0%}"
    else:
        display = f"{label} · {holder_label} · {best_conf:.0%}"
    return {
        "group_id": group_id,
        "type": label,
        "holder_id": holder_id,
        "holder_label": holder_label,
        "hand": hand,
        "first_seen_s": round(first_seen_s, 2) if first_seen_s is not None else None,
        "last_seen_s": round(last_seen_s, 2) if last_seen_s is not None else None,
        "first_seen_ts": first_seen_ts,
        "last_seen_ts": last_seen_ts,
        "best_confidence": best_conf,
        "detections_count": detections_count,
        "review_required": review_required,
        "severity": severity,
        "vote_totals": {k: round(v, 3) for k, v in sorted(vote_totals.items(), key=lambda kv: -kv[1])},
        "display_text": display,
    }


class WeaponEpisodeTracker:
    """Tracks physical weapons and enforces ONE winning weapon label per person.

    - Uploaded video (live_mode=False): sums confidence votes across the whole video.
    - Live stream (live_mode=True): sums confidence votes across the last 3 seconds
      with hysteresis so labels do not flip frame-by-frame.
    - Two weapons for the same person are returned ONLY if two separate,
      non-overlapping objects in different hands (Left vs Right) were visible
      together in the same frame for >= dual_weapon_min_frames (default 10).
    """

    def __init__(
        self,
        max_gap_s: float = 5.0,
        iou_thresh: float = 0.15,
        containment_thresh: float = 0.45,
        center_dist_thresh: float = 1.6,
        close_margin_ratio: float = 0.15,
        dual_weapon_min_frames: int = 10,
        live_mode: bool = False,
        live_window_s: float = 3.0,
    ) -> None:
        self.max_gap_s = max_gap_s
        self.iou_thresh = iou_thresh
        self.containment_thresh = containment_thresh
        self.center_dist_thresh = center_dist_thresh
        self.close_margin_ratio = close_margin_ratio
        self.dual_weapon_min_frames = dual_weapon_min_frames
        self.live_mode = live_mode
        self.live_window_s = live_window_s
        self.episodes: list[PhysicalWeaponEpisode] = []
        self._next_id = 1
        # (min_ep_id, max_ep_id) -> count of frames seen together, non-overlapping, in different hands
        self._dual_hand_frames: Counter[tuple[int, int]] = Counter()
        # Hysteresis memory: person_key -> last emitted label
        self._last_label_by_person: dict[str, str] = {}
        # Track episodes linked together across track-ID changes
        self._merged_person_links: list[tuple[int, int]] = []

    def reset(self) -> None:
        self.episodes.clear()
        self._next_id = 1
        self._dual_hand_frames.clear()
        self._last_label_by_person.clear()
        self._merged_person_links.clear()

    def _time_gap(self, ep: PhysicalWeaponEpisode, timestamp: float, media_time_s: float | None) -> float:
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
        if bbox is not None and ep.last_bbox is not None:
            iou = bbox_iou(ep.last_bbox, bbox)
            contain = bbox_containment(ep.last_bbox, bbox)
            dist = bbox_center_dist_norm(ep.last_bbox, bbox)
            if iou >= self.iou_thresh or contain >= self.containment_thresh or dist <= self.center_dist_thresh:
                return iou * 2.0 + contain * 1.0 + max(0.0, self.center_dist_thresh - dist)
            return None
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
    ) -> dict[int, dict[str, Any]]:
        """Process detections from ONE frame and return {id(wp): resolved_person_weapon_dict}."""
        assigned_ep_ids: set[int] = set()
        frame_ep_obs: list[tuple[PhysicalWeaponEpisode, tuple[float, float, float, float] | None, str | None]] = []
        wp_to_ep: dict[int, PhysicalWeaponEpisode] = {}

        for wp in weapons:
            bbox = _valid_bbox(getattr(wp, "bbox", None))
            holder_id = getattr(wp, "linked_track_id", None)
            hand = _norm_hand(getattr(wp, "linked_hand", None))
            object_id = getattr(wp, "object_id", None)
            object_key = getattr(wp, "object_key", None)
            class_name = str(getattr(wp, "class_name", "unknown"))
            confidence = float(getattr(wp, "confidence", 0.0))

            best_ep: PhysicalWeaponEpisode | None = None
            best_score = -1.0
            for ep in self.episodes:
                if self._time_gap(ep, timestamp, media_time_s) > self.max_gap_s:
                    continue
                if ep.group_id in assigned_ep_ids and bbox is not None:
                    if ep.last_bbox is None:
                        continue
                    same_iou = bbox_iou(ep.last_bbox, bbox)
                    same_contain = bbox_containment(ep.last_bbox, bbox)
                    if same_iou < 0.35 and same_contain < 0.50:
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
                hand=hand,
                object_id=object_id,
                object_key=object_key,
            )
            assigned_ep_ids.add(best_ep.group_id)
            wp_to_ep[id(wp)] = best_ep
            frame_ep_obs.append((best_ep, bbox, hand))

        # Check co-occurrence of two separate, non-overlapping objects in DIFFERENT hands
        for i in range(len(frame_ep_obs)):
            ep1, b1, h1 = frame_ep_obs[i]
            for j in range(i + 1, len(frame_ep_obs)):
                ep2, b2, h2 = frame_ep_obs[j]
                if ep1.group_id == ep2.group_id:
                    continue
                if b1 is None or b2 is None:
                    continue
                if bbox_iou(b1, b2) >= 0.25 or bbox_containment(b1, b2) >= 0.35:
                    continue
                if h1 and h2 and h1 != h2:
                    pair = (min(ep1.group_id, ep2.group_id), max(ep1.group_id, ep2.group_id))
                    self._dual_hand_frames[pair] += 1

        # Build resolved per-person dict so pipeline/overlay/alerts/reports ALL use the winner
        resolved_list = self.snapshot(now_ts=timestamp)
        ep_to_resolved: dict[int, dict[str, Any]] = {}
        for entry in resolved_list:
            for eid in entry.get("_episode_ids", [entry["group_id"]]):
                ep_to_resolved[eid] = entry

        out: dict[int, dict[str, Any]] = {}
        for wp_id, ep in wp_to_ep.items():
            if ep.group_id in ep_to_resolved:
                out[wp_id] = ep_to_resolved[ep.group_id]
        return out

    def _cluster_episodes_by_person(self) -> list[list[PhysicalWeaponEpisode]]:
        """Group episodes belonging to the same person (same holder_id OR unlinked overlap)."""
        if not self.episodes:
            return []

        parent = {ep.group_id: ep.group_id for ep in self.episodes}

        def find(x: int) -> int:
            while parent[x] != x:
                parent[x] = parent[parent[x]]
                x = parent[x]
            return x

        def union(a: int, b: int) -> None:
            ra, rb = find(a), find(b)
            if ra != rb:
                parent[rb] = ra

        # 1. Merge episodes that share the same known holder_id
        eps_by_holder: dict[int, list[PhysicalWeaponEpisode]] = {}
        for ep in self.episodes:
            hid = ep.best_holder_id()
            if hid is not None:
                eps_by_holder.setdefault(hid, []).append(ep)
        for group in eps_by_holder.values():
            for i in range(1, len(group)):
                union(group[0].group_id, group[i].group_id)

        # 2. Merge episodes whose bounding boxes overlap across frames
        #    (handles track ID changes and 'unlinked' detections of the same object)
        for i in range(len(self.episodes)):
            e1 = self.episodes[i]
            for j in range(i + 1, len(self.episodes)):
                e2 = self.episodes[j]
                h1, h2 = e1.best_holder_id(), e2.best_holder_id()
                # Never merge two DIFFERENT known people unless their weapon box actually overlaps
                if e1.last_bbox is not None and e2.last_bbox is not None:
                    iou = bbox_iou(e1.last_bbox, e2.last_bbox)
                    contain = bbox_containment(e1.last_bbox, e2.last_bbox)
                    dist = bbox_center_dist_norm(e1.last_bbox, e2.last_bbox)
                    if h1 is not None and h2 is not None and h1 != h2:
                        # Only merge different track IDs if the exact object overlapped in time/space
                        if iou >= 0.30 or contain >= 0.50:
                            union(e1.group_id, e2.group_id)
                    elif h1 is None or h2 is None:
                        if iou >= 0.15 or contain >= 0.40 or dist <= self.center_dist_thresh:
                            union(e1.group_id, e2.group_id)

        clusters: dict[int, list[PhysicalWeaponEpisode]] = {}
        for ep in self.episodes:
            clusters.setdefault(find(ep.group_id), []).append(ep)
        return list(clusters.values())

    def snapshot(self, min_detections: int = 1, now_ts: float | None = None) -> list[dict[str, Any]]:
        """Return resolved weapon entries: ONE per person unless 2-hand >= 10 frames rule triggers."""
        clusters = self._cluster_episodes_by_person()
        results: list[dict[str, Any]] = []
        cutoff_ts = (now_ts - self.live_window_s) if (self.live_mode and now_ts is not None) else None

        for cluster in clusters:
            # Determine if this person has a qualifying dual-hand pair (>= dual_weapon_min_frames)
            dual_pair: tuple[int, int] | None = None
            cluster_ids = {ep.group_id for ep in cluster}
            best_pair_hits = 0
            for (a, b), hits in self._dual_hand_frames.items():
                if a in cluster_ids and b in cluster_ids and hits >= self.dual_weapon_min_frames:
                    if hits > best_pair_hits:
                        best_pair_hits = hits
                        dual_pair = (a, b)

            # Pick the best known holder_id across the entire person cluster
            holder_counts: Counter[int] = Counter()
            holder_weights: dict[int, float] = {}
            for ep in cluster:
                for hid, cnt in ep.holder_votes.items():
                    holder_counts[hid] += cnt
                for hid, w in ep.holder_weights.items():
                    holder_weights[hid] = holder_weights.get(hid, 0.0) + w
            person_holder_id = (
                max(holder_weights.keys(), key=lambda h: (holder_counts[h], holder_weights[h]))
                if holder_weights
                else None
            )

            sub_groups: list[list[PhysicalWeaponEpisode]]
            if dual_pair is not None:
                ep_map = {ep.group_id: ep for ep in cluster}
                sub_groups = [[ep_map[dual_pair[0]]], [ep_map[dual_pair[1]]]]
                # Fold any other minor episodes of the same person into the closer sub-group by hand/box
                for ep in cluster:
                    if ep.group_id in dual_pair:
                        continue
                    eh = ep.best_hand()
                    if eh and eh == sub_groups[1][0].best_hand():
                        sub_groups[1].append(ep)
                    else:
                        sub_groups[0].append(ep)
            else:
                sub_groups = [cluster]

            for sg_idx, sg in enumerate(sub_groups):
                vote_totals: dict[str, float] = {}
                best_conf_by_class: dict[str, float] = {}
                total_dets = 0
                first_ts = min(ep.first_seen_ts for ep in sg)
                last_ts = max(ep.last_seen_ts for ep in sg)
                first_s_vals = [ep.first_seen_s for ep in sg if ep.first_seen_s is not None]
                last_s_vals = [ep.last_seen_s for ep in sg if ep.last_seen_s is not None]
                first_s = min(first_s_vals) if first_s_vals else None
                last_s = max(last_s_vals) if last_s_vals else None

                for ep in sg:
                    for obs in ep.observations:
                        if cutoff_ts is not None and obs.timestamp < cutoff_ts:
                            continue
                        total_dets += 1
                        if obs.weapon_type != REVIEW_LABEL:
                            vote_totals[obs.weapon_type] = vote_totals.get(obs.weapon_type, 0.0) + max(0.01, obs.confidence)
                            if obs.confidence > best_conf_by_class.get(obs.weapon_type, 0.0):
                                best_conf_by_class[obs.weapon_type] = obs.confidence

                if not vote_totals and cutoff_ts is not None:
                    # Live window empty for this person; skip stale entry
                    continue
                if min_detections > 1 and total_dets < min_detections and len(results) > 0:
                    continue

                # If live window had only REVIEW_LABEL or whole-video fallback
                if not vote_totals:
                    for ep in sg:
                        for k, v in ep.vote_totals.items():
                            vote_totals[k] = vote_totals.get(k, 0.0) + v
                        for k, v in ep.best_conf_by_class.items():
                            if v > best_conf_by_class.get(k, 0.0):
                                best_conf_by_class[k] = v
                    total_dets = sum(ep.detections_count for ep in sg)

                person_key = f"p:{person_holder_id if person_holder_id is not None else min(ep.group_id for ep in sg)}:{sg_idx}"
                prev_label = self._last_label_by_person.get(person_key) if self.live_mode else None
                label, review_req, best_conf, sev = _pick_winner(
                    vote_totals,
                    best_conf_by_class,
                    close_margin_ratio=self.close_margin_ratio,
                    prev_label=prev_label,
                )
                if self.live_mode:
                    self._last_label_by_person[person_key] = label

                primary_id = min(ep.group_id for ep in sg)
                hand = next((ep.best_hand() for ep in sg if ep.best_hand()), None)
                entry = _format_entry(
                    group_id=primary_id,
                    label=label,
                    holder_id=person_holder_id,
                    first_seen_s=first_s,
                    last_seen_s=last_s,
                    first_seen_ts=first_ts,
                    last_seen_ts=last_ts,
                    best_conf=best_conf,
                    detections_count=total_dets,
                    review_required=review_req,
                    severity=sev,
                    vote_totals=vote_totals,
                    hand=hand,
                )
                entry["_episode_ids"] = [ep.group_id for ep in sg]
                results.append(entry)

        return sorted(results, key=lambda r: r["group_id"])


def group_weapon_detections(
    items: list[dict[str, Any]],
    *,
    max_gap_s: float = 5.0,
    close_margin_ratio: float = 0.15,
    dual_weapon_min_frames: int = 10,
) -> list[dict[str, Any]]:
    """Batch-group weapon detection dicts into ONE entry per person (unless 10-frame dual-hand)."""
    if not items:
        return []

    def _sort_key(x: dict[str, Any]) -> tuple[float, float]:
        mt = x.get("media_time_s")
        ts = float(x.get("timestamp") or 0.0)
        return (float(mt) if mt is not None else ts, ts)

    ordered = sorted(items, key=_sort_key)
    tracker = WeaponEpisodeTracker(
        max_gap_s=max_gap_s,
        close_margin_ratio=close_margin_ratio,
        dual_weapon_min_frames=dual_weapon_min_frames,
    )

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
            self.linked_hand = d.get("hand") or d.get("linked_hand")
            self.object_id = d.get("object_id")
            self.object_key = d.get("object_key")
            self.class_name = d.get("class_name", "unknown")
            self.confidence = float(d.get("confidence") or 0.0)

    for bucket in buckets:
        lead = bucket[0]
        tracker.update(
            [_ItemWrap(d) for d in bucket],
            timestamp=float(lead.get("timestamp") or 0.0),
            media_time_s=lead.get("media_time_s"),
            frame_index=lead.get("frame_index"),
        )

    out = tracker.snapshot()
    for e in out:
        e.pop("_episode_ids", None)
    return out
