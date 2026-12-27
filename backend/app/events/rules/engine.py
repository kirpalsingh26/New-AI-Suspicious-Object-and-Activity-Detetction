from __future__ import annotations

import math
from collections import deque
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any

from app.core.config import config_manager
from app.events.rules.geometry import is_schedule_active, point_in_polygon
from app.vision.types import TrackState, WeaponCandidate

BAG_CLASSES = {"backpack", "handbag", "suitcase"}


def build_summary_text(
    label: str,
    camera_name: str,
    zone_name: str | None,
    severity: str,
    explanation: dict[str, Any],
    is_uncertain: bool,
) -> str:
    prefix = "Review required: " if is_uncertain else ""
    where = f" in zone '{zone_name}'" if zone_name else ""
    reason = explanation.get("reason", "")
    return f"{prefix}{label} ({severity.upper()}) detected on {camera_name}{where}. {reason}".strip()


@dataclass
class _TrackTimers:
    zone_enter_ts: dict[int, float] = field(default_factory=dict)
    zone_alerted_intrusion: set[int] = field(default_factory=set)
    zone_alerted_loitering: set[int] = field(default_factory=set)
    fall_start_ts: float | None = None
    running_start_ts: float | None = None
    covered_face_start_ts: float | None = None
    anchor_pos: tuple[float, float] | None = None
    anchor_ts: float = 0.0
    climbing_start_ts: float | None = None
    prev_foot_y: float | None = None
    vandalism_start_ts: float | None = None
    last_wrist_px: dict[str, tuple[float, float, float]] = field(default_factory=dict)


@dataclass
class _BagState:
    track_id: int
    last_pos: tuple[float, float]
    still_since: float
    last_owner_id: int | None = None
    owner_away_since: float | None = None
    prev_owner_id: int | None = None
    owner_changed_ts: float | None = None


class RuleEngine:
    """Stateful rule engine evaluating all surveillance events with full explanations."""

    def __init__(self) -> None:
        self._timers: dict[tuple[int, int], _TrackTimers] = {}
        self._bags: dict[tuple[int, int], _BagState] = {}
        self._crowd_hist: dict[int, deque[tuple[float, int, float]]] = {}
        self._fight_windows: dict[int, deque[tuple[float, bool]]] = {}

    def _timer(self, camera_id: int, track_id: int) -> _TrackTimers:
        key = (camera_id, track_id)
        if key not in self._timers:
            self._timers[key] = _TrackTimers()
        return self._timers[key]

    def evaluate(
        self,
        camera_id: int,
        camera_name: str,
        frame_w: int,
        frame_h: int,
        tracks: list[TrackState],
        weapons: list[WeaponCandidate],
        zones: list[dict[str, Any]],
        timestamp: float,
        now_dt: datetime | None = None,
        physical_weapon_map: dict[int, dict[str, Any]] | None = None,
    ) -> list[dict[str, Any]]:
        cfg = config_manager.get("rules", {}) or {}
        now_dt = now_dt or datetime.fromtimestamp(timestamp)
        events: list[dict[str, Any]] = []

        persons = [t for t in tracks if t.class_name == "person"]
        bags = [t for t in tracks if t.class_name in BAG_CLASSES]

        active_zones = [
            z for z in zones
            if z.get("enabled", True) and is_schedule_active(z.get("schedules") or [], now_dt)
        ]

        # Track zone membership using normalized foot point
        for tr in persons:
            nx = tr.foot_point[0] / max(1, frame_w)
            ny = tr.foot_point[1] / max(1, frame_h)
            tr.in_zones = []
            tm = self._timer(camera_id, tr.track_id)
            currently_in: set[int] = set()

            for z in active_zones:
                zid = int(z["id"])
                if point_in_polygon(nx, ny, z.get("polygon_json") or []):
                    tr.in_zones.append(zid)
                    currently_in.add(zid)
                    if zid not in tm.zone_enter_ts:
                        tm.zone_enter_ts[zid] = timestamp
                    dwell = timestamp - tm.zone_enter_ts[zid]
                    overrides = z.get("overrides_json") or {}

                    # 1. Intrusion (restricted zones)
                    rcfg = cfg.get("intrusion", {})
                    if rcfg.get("enabled", True) and z.get("zone_type", "restricted") == "restricted":
                        need = float(overrides.get("intrusion_dwell_seconds", rcfg.get("dwell_seconds", 1.0)))
                        if dwell >= need and zid not in tm.zone_alerted_intrusion:
                            tm.zone_alerted_intrusion.add(zid)
                            expl = {
                                "rule": "intrusion",
                                "model": "yolo_bytetrack_zone",
                                "dwell_seconds": round(dwell, 2),
                                "threshold_seconds": need,
                                "track_id": tr.track_id,
                                "confidence": tr.confidence,
                                "reason": f"Person #{tr.track_id} remained inside restricted zone '{z['name']}' for {dwell:.1f}s (threshold {need:.1f}s).",
                            }
                            sev = str(rcfg.get("severity", "high"))
                            events.append({
                                "camera_id": camera_id,
                                "zone_id": zid,
                                "zone_name": z["name"],
                                "event_type": "intrusion",
                                "label": "Zone Intrusion",
                                "severity": sev,
                                "confidence": round(min(1.0, tr.confidence), 3),
                                "track_ids": [tr.track_id],
                                "is_uncertain": False,
                                "explanation": expl,
                                "summary_text": build_summary_text("Zone Intrusion", camera_name, z["name"], sev, expl, False),
                                "cooldown_key": f"intrusion:{camera_id}:{zid}:{tr.track_id}",
                                "timestamp": timestamp,
                            })

                    # 2. Loitering
                    lcfg = cfg.get("loitering", {})
                    if lcfg.get("enabled", True):
                        need_l = float(overrides.get("loitering_dwell_seconds", lcfg.get("dwell_seconds", 60.0)))
                        if dwell >= need_l and zid not in tm.zone_alerted_loitering:
                            tm.zone_alerted_loitering.add(zid)
                            expl = {
                                "rule": "loitering",
                                "model": "yolo_bytetrack_zone",
                                "dwell_seconds": round(dwell, 2),
                                "threshold_seconds": need_l,
                                "track_id": tr.track_id,
                                "confidence": tr.confidence,
                                "reason": f"Person #{tr.track_id} loitered in zone '{z['name']}' for {dwell:.1f}s (threshold {need_l:.1f}s).",
                            }
                            sev = str(lcfg.get("severity", "medium"))
                            events.append({
                                "camera_id": camera_id,
                                "zone_id": zid,
                                "zone_name": z["name"],
                                "event_type": "loitering",
                                "label": "Loitering",
                                "severity": sev,
                                "confidence": round(min(1.0, tr.confidence), 3),
                                "track_ids": [tr.track_id],
                                "is_uncertain": False,
                                "explanation": expl,
                                "summary_text": build_summary_text("Loitering", camera_name, z["name"], sev, expl, False),
                                "cooldown_key": f"loitering:{camera_id}:{zid}:{tr.track_id}",
                                "timestamp": timestamp,
                            })

                    # 12. Covered face inside restricted zone
                    ccfg = cfg.get("covered_face", {})
                    if ccfg.get("enabled", True) and z.get("zone_type", "restricted") == "restricted":
                        if tr.face and tr.face.covered:
                            if tm.covered_face_start_ts is None:
                                tm.covered_face_start_ts = timestamp
                            held = timestamp - tm.covered_face_start_ts
                            need_c = float(ccfg.get("hold_seconds", 3.0))
                            if held >= need_c:
                                tm.covered_face_start_ts = timestamp + 5.0
                                expl = {
                                    "rule": "covered_face",
                                    "model": "mediapipe_face",
                                    "held_seconds": round(held, 2),
                                    "threshold_seconds": need_c,
                                    "reason": f"Person #{tr.track_id} appeared to have a covered face in '{z['name']}' for {held:.1f}s. {tr.face.reason}",
                                }
                                sev = str(ccfg.get("severity", "medium"))
                                events.append({
                                    "camera_id": camera_id,
                                    "zone_id": zid,
                                    "zone_name": z["name"],
                                    "event_type": "covered_face",
                                    "label": "Possible Covered Face",
                                    "severity": sev,
                                    "confidence": 0.65,
                                    "track_ids": [tr.track_id],
                                    "is_uncertain": True,
                                    "explanation": expl,
                                    "summary_text": build_summary_text("Possible Covered Face", camera_name, z["name"], sev, expl, True),
                                    "cooldown_key": f"covered_face:{camera_id}:{zid}:{tr.track_id}",
                                    "timestamp": timestamp,
                                })
                        else:
                            tm.covered_face_start_ts = None

            # Reset zone timers for exited zones
            exited = [zid for zid in tm.zone_enter_ts if zid not in currently_in]
            for zid in exited:
                tm.zone_enter_ts.pop(zid, None)
                tm.zone_alerted_intrusion.discard(zid)
                tm.zone_alerted_loitering.discard(zid)

            # 3. Fall detection (torso near horizontal + bbox wide/low, held for 3s)
            fcfg = cfg.get("fall", {})
            if fcfg.get("enabled", True):
                bw = max(1.0, tr.bbox[2] - tr.bbox[0])
                bh = max(1.0, tr.bbox[3] - tr.bbox[1])
                ratio = bw / bh
                torso_ang = tr.pose.torso_angle_deg if tr.pose else None
                ang_thresh = float(fcfg.get("angle_threshold_deg", 55.0))
                ratio_thresh = float(fcfg.get("low_ratio", 0.65))
                is_horizontal = (torso_ang is not None and torso_ang >= ang_thresh) or (ratio >= max(1.15, ratio_thresh + 0.5))
                if is_horizontal:
                    tr.activity = "falling"
                    if tm.fall_start_ts is None:
                        tm.fall_start_ts = timestamp
                    held = timestamp - tm.fall_start_ts
                    need_f = float(fcfg.get("hold_seconds", 3.0))
                    if held >= need_f:
                        tm.fall_start_ts = timestamp + 5.0
                        expl = {
                            "rule": "fall",
                            "model": "yolo_pose_rule",
                            "torso_angle_deg": round(torso_ang, 1) if torso_ang is not None else None,
                            "bbox_aspect_ratio": round(ratio, 2),
                            "held_seconds": round(held, 2),
                            "threshold_seconds": need_f,
                            "reason": f"Person #{tr.track_id} remained horizontal/low for {held:.1f}s (angle={torso_ang}, w/h={ratio:.2f}).",
                        }
                        sev = str(fcfg.get("severity", "high"))
                        events.append({
                            "camera_id": camera_id,
                            "zone_id": tr.in_zones[0] if tr.in_zones else None,
                            "event_type": "fall",
                            "label": "Possible Fall",
                            "severity": sev,
                            "confidence": 0.78 if torso_ang is not None else 0.62,
                            "track_ids": [tr.track_id],
                            "is_uncertain": True,
                            "explanation": expl,
                            "summary_text": build_summary_text("Possible Fall", camera_name, None, sev, expl, True),
                            "cooldown_key": f"fall:{camera_id}:{tr.track_id}",
                            "timestamp": timestamp,
                        })
                else:
                    tm.fall_start_ts = None

            # 4. Prolonged inactivity
            icfg = cfg.get("inactivity", {})
            if icfg.get("enabled", True):
                if tm.anchor_pos is None:
                    tm.anchor_pos = tr.center
                    tm.anchor_ts = timestamp
                else:
                    disp = math.hypot(tr.center[0] - tm.anchor_pos[0], tr.center[1] - tm.anchor_pos[1])
                    if disp / max(1.0, tr.height_px) > float(icfg.get("max_displacement_ratio", 0.08)):
                        tm.anchor_pos = tr.center
                        tm.anchor_ts = timestamp
                    else:
                        still_for = timestamp - tm.anchor_ts
                        need_i = float(icfg.get("hold_seconds", 120.0))
                        if still_for >= need_i:
                            tr.activity = "inactive"
                            tm.anchor_ts = timestamp
                            expl = {
                                "rule": "inactivity",
                                "model": "bytetrack_motion",
                                "still_seconds": round(still_for, 1),
                                "threshold_seconds": need_i,
                                "reason": f"Person #{tr.track_id} showed minimal movement for {still_for:.1f}s.",
                            }
                            sev = str(icfg.get("severity", "medium"))
                            events.append({
                                "camera_id": camera_id,
                                "zone_id": tr.in_zones[0] if tr.in_zones else None,
                                "event_type": "inactivity",
                                "label": "Prolonged Inactivity",
                                "severity": sev,
                                "confidence": 0.72,
                                "track_ids": [tr.track_id],
                                "is_uncertain": True,
                                "explanation": expl,
                                "summary_text": build_summary_text("Prolonged Inactivity", camera_name, None, sev, expl, True),
                                "cooldown_key": f"inactivity:{camera_id}:{tr.track_id}",
                                "timestamp": timestamp,
                            })

            # 5. Running
            runcfg = cfg.get("running", {})
            run_thresh = float(runcfg.get("speed_heights_per_sec", 1.6))
            if runcfg.get("enabled", True) and tr.speed_hps >= run_thresh:
                if tr.activity != "falling":
                    tr.activity = "running"
                if tm.running_start_ts is None:
                    tm.running_start_ts = timestamp
                held_r = timestamp - tm.running_start_ts
                need_r = float(runcfg.get("hold_seconds", 1.0))
                if held_r >= need_r:
                    tm.running_start_ts = timestamp + 3.0
                    expl = {
                        "rule": "running",
                        "model": "bytetrack_speed",
                        "speed_hps": tr.speed_hps,
                        "threshold_hps": run_thresh,
                        "held_seconds": round(held_r, 2),
                        "reason": f"Person #{tr.track_id} moved at {tr.speed_hps:.2f} body-heights/s (limit {run_thresh:.2f}) for {held_r:.1f}s.",
                    }
                    sev = str(runcfg.get("severity", "low"))
                    events.append({
                        "camera_id": camera_id,
                        "zone_id": tr.in_zones[0] if tr.in_zones else None,
                        "event_type": "running",
                        "label": "Running Detected",
                        "severity": sev,
                        "confidence": 0.74,
                        "track_ids": [tr.track_id],
                        "is_uncertain": False,
                        "explanation": expl,
                        "summary_text": build_summary_text("Running Detected", camera_name, None, sev, expl, False),
                        "cooldown_key": f"running:{camera_id}:{tr.track_id}",
                        "timestamp": timestamp,
                    })
            else:
                tm.running_start_ts = None

            # 14. Climbing (sustained vertical upward motion)
            clcfg = cfg.get("climbing", {})
            if clcfg.get("enabled", True):
                if tm.prev_foot_y is not None:
                    up_px = tm.prev_foot_y - tr.foot_point[1]
                    if up_px / max(1.0, tr.height_px) > 0.08:
                        if tm.climbing_start_ts is None:
                            tm.climbing_start_ts = timestamp
                        elif timestamp - tm.climbing_start_ts >= 1.5:
                            tm.climbing_start_ts = None
                            expl = {
                                "rule": "climbing",
                                "model": "bytetrack_vertical_motion",
                                "reason": f"Person #{tr.track_id} exhibited sustained upward vertical movement consistent with possible climbing.",
                            }
                            sev = str(clcfg.get("severity", "high"))
                            events.append({
                                "camera_id": camera_id,
                                "zone_id": tr.in_zones[0] if tr.in_zones else None,
                                "event_type": "climbing",
                                "label": "Possible Climbing",
                                "severity": sev,
                                "confidence": 0.58,
                                "track_ids": [tr.track_id],
                                "is_uncertain": True,
                                "explanation": expl,
                                "summary_text": build_summary_text("Possible Climbing", camera_name, None, sev, expl, True),
                                "cooldown_key": f"climbing:{camera_id}:{tr.track_id}",
                                "timestamp": timestamp,
                            })
                    else:
                        tm.climbing_start_ts = None
                tm.prev_foot_y = tr.foot_point[1]

            # 13. Possible vandalism (prolonged close interaction with hands inside restricted zone)
            vcfg = cfg.get("possible_vandalism", {})
            if vcfg.get("enabled", True) and tr.in_zones and tr.hands:
                any_raised = any(h.raised for h in tr.hands)
                if any_raised and tr.speed_hps < 0.6:
                    if tm.vandalism_start_ts is None:
                        tm.vandalism_start_ts = timestamp
                    elif timestamp - tm.vandalism_start_ts >= float(vcfg.get("zone_interaction_seconds", 5.0)):
                        tm.vandalism_start_ts = None
                        expl = {
                            "rule": "possible_vandalism",
                            "model": "mediapipe_hands_zone",
                            "reason": f"Person #{tr.track_id} held raised hands while stationary inside a monitored/restricted zone.",
                        }
                        sev = str(vcfg.get("severity", "medium"))
                        events.append({
                            "camera_id": camera_id,
                            "zone_id": tr.in_zones[0],
                            "event_type": "possible_vandalism",
                            "label": "Possible Vandalism",
                            "severity": sev,
                            "confidence": 0.52,
                            "track_ids": [tr.track_id],
                            "is_uncertain": True,
                            "explanation": expl,
                            "summary_text": build_summary_text("Possible Vandalism", camera_name, None, sev, expl, True),
                            "cooldown_key": f"vandalism:{camera_id}:{tr.track_id}",
                            "timestamp": timestamp,
                        })
                else:
                    tm.vandalism_start_ts = None

        # 6. Crowd surge
        ccfg_s = cfg.get("crowd_surge", {})
        if ccfg_s.get("enabled", True):
            win = float(ccfg_s.get("window_seconds", 5.0))
            mean_spd = (sum(p.speed_hps for p in persons) / len(persons)) if persons else 0.0
            dq = self._crowd_hist.setdefault(camera_id, deque())
            dq.append((timestamp, len(persons), mean_spd))
            while dq and timestamp - dq[0][0] > win:
                dq.popleft()
            if len(dq) >= 2 and len(persons) >= int(ccfg_s.get("min_people", 4)):
                base_count = dq[0][1]
                base_spd = dq[0][2]
                c_delta = len(persons) - base_count
                s_delta = mean_spd - base_spd
                if c_delta >= int(ccfg_s.get("count_delta", 4)) or s_delta >= float(ccfg_s.get("mean_speed_delta", 1.2)):
                    expl = {
                        "rule": "crowd_surge",
                        "model": "bytetrack_crowd",
                        "count_now": len(persons),
                        "count_delta": c_delta,
                        "mean_speed_delta": round(s_delta, 2),
                        "window_seconds": win,
                        "reason": f"Crowd surged to {len(persons)} people (delta {c_delta:+d}, speed delta {s_delta:+.2f} h/s) within {win:.0f}s.",
                    }
                    sev = str(ccfg_s.get("severity", "medium"))
                    events.append({
                        "camera_id": camera_id,
                        "zone_id": None,
                        "event_type": "crowd_surge",
                        "label": "Crowd Surge",
                        "severity": sev,
                        "confidence": 0.76,
                        "track_ids": [p.track_id for p in persons],
                        "is_uncertain": False,
                        "explanation": expl,
                        "summary_text": build_summary_text("Crowd Surge", camera_name, None, sev, expl, False),
                        "cooldown_key": f"crowd_surge:{camera_id}",
                        "timestamp": timestamp,
                    })

        # 7. Weapon detected (show/alert even if unlinked to a hand; one alert per physical weapon group)
        wcfg = cfg.get("weapon_held", {})
        if wcfg.get("enabled", True):
            req_hits = int(wcfg.get("frames_required", 5))
            require_link = bool(config_manager.get("models.weapons.require_hand_link", False))
            for wp in weapons:
                ep = (physical_weapon_map or {}).get(id(wp))
                eff_holder = ep["holder_id"] if ep is not None else wp.linked_track_id
                if wp.consecutive_hits >= req_hits and (not require_link or eff_holder is not None):
                    if ep is not None:
                        eff_class = str(ep["type"])
                        eff_conf = float(ep["best_confidence"])
                        eff_sev = str(ep["severity"])
                        eff_review = bool(ep["review_required"])
                        cooldown_key = f"weapon:{camera_id}:phys-{ep['group_id']}"
                        group_id = ep["group_id"]
                        label = eff_class
                    else:
                        eff_class = wp.class_name
                        eff_conf = wp.confidence
                        eff_sev = str(wcfg.get("firearm_severity", "critical")) if wp.group_type == "firearm" else str(wcfg.get("other_severity", "high"))
                        eff_review = wp.review_required
                        cooldown_key = f"weapon:{camera_id}:{wp.object_key or wp.object_id or 'untracked'}"
                        group_id = wp.object_id
                        label = f"Possible Weapon ({eff_class})"
                    if eff_holder is not None:
                        hand_txt = wp.linked_hand or "hand"
                        link_desc = f"linked to person #{eff_holder}'s {hand_txt}"
                        tid_list = [eff_holder]
                    else:
                        link_desc = "(not linked to a hand)"
                        tid_list = []
                    expl: dict[str, Any] = {
                        "rule": "weapon_held",
                        "model": wp.source_model,
                        "weapon_class": eff_class,
                        "weapon_group_id": group_id,
                        "weapon_object_id": wp.object_id,
                        "weapon_object_key": wp.object_key,
                        "group": wp.group_type,
                        "length_class": wp.length_class,
                        "confidence": eff_conf,
                        "bbox": [round(float(v), 1) for v in wp.bbox] if wp.bbox else None,
                        "class_scores": wp.class_scores,
                        "review_required": eff_review,
                        "linked_track_id": eff_holder,
                        "linked_hand": wp.linked_hand,
                        "hits": f"{wp.consecutive_hits}/{wp.window_size}",
                        "reason": (
                            f"Unidentified weapon requires human review {link_desc}."
                            if eff_review
                            else f"Detected {eff_class} ({wp.group_type}, {wp.length_class}) {link_desc} in {wp.consecutive_hits}/{wp.window_size} frames."
                        ),
                    }
                    if ep is not None:
                        expl["first_seen_s"] = ep.get("first_seen_s")
                        expl["last_seen_s"] = ep.get("last_seen_s")
                        expl["detections_count"] = ep.get("detections_count")
                        expl["vote_totals"] = ep.get("vote_totals")
                    events.append({
                        "camera_id": camera_id,
                        "zone_id": None,
                        "event_type": "weapon_held",
                        "label": label,
                        "severity": eff_sev,
                        "confidence": eff_conf,
                        "track_ids": tid_list,
                        "is_uncertain": True,
                        "explanation": expl,
                        "summary_text": build_summary_text(label, camera_name, None, eff_sev, expl, True),
                        "cooldown_key": cooldown_key,
                        "timestamp": timestamp,
                    })

        # 8. Possible punch / slap (fast wrist motion toward another person)
        pcfg = cfg.get("possible_punch_slap", {})
        if pcfg.get("enabled", True) and len(persons) >= 2:
            w_thresh = float(pcfg.get("wrist_speed_heights_per_sec", 3.5))
            prox_h = float(pcfg.get("proximity_heights", 1.2))
            for p in persons:
                tm = self._timer(camera_id, p.track_id)
                for h in p.hands:
                    prev = tm.last_wrist_px.get(h.handedness)
                    tm.last_wrist_px[h.handedness] = (h.wrist_px[0], h.wrist_px[1], timestamp)
                    if prev is None:
                        continue
                    dt = max(1e-3, timestamp - prev[2])
                    speed_w = (math.hypot(h.wrist_px[0] - prev[0], h.wrist_px[1] - prev[1]) / max(1.0, p.height_px)) / dt
                    if speed_w < w_thresh:
                        continue
                    for other in persons:
                        if other.track_id == p.track_id:
                            continue
                        dist_h = math.hypot(h.wrist_px[0] - other.center[0], h.wrist_px[1] - other.center[1]) / max(1.0, other.height_px)
                        if dist_h <= prox_h:
                            expl = {
                                "rule": "possible_punch_slap",
                                "model": "mediapipe_hands_motion",
                                "wrist_speed_hps": round(speed_w, 2),
                                "distance_heights": round(dist_h, 2),
                                "reason": f"Fast wrist motion ({speed_w:.2f} h/s) from person #{p.track_id} toward person #{other.track_id} ({dist_h:.2f} heights away).",
                            }
                            sev = str(pcfg.get("severity", "high"))
                            events.append({
                                "camera_id": camera_id,
                                "zone_id": None,
                                "event_type": "possible_punch_slap",
                                "label": "Possible Punch/Slap",
                                "severity": sev,
                                "confidence": 0.62,
                                "track_ids": [p.track_id, other.track_id],
                                "is_uncertain": True,
                                "explanation": expl,
                                "summary_text": build_summary_text("Possible Punch/Slap", camera_name, None, sev, expl, True),
                                "cooldown_key": f"punch:{camera_id}:{min(p.track_id, other.track_id)}:{max(p.track_id, other.track_id)}",
                                "timestamp": timestamp,
                            })
                            break

        # 9. Possible fight (close pair + high motion over 2 windows)
        fgcfg = cfg.get("possible_fight", {})
        if fgcfg.get("enabled", True):
            close_fight = False
            fight_ids: list[int] = []
            prox_f = float(fgcfg.get("proximity_heights", 1.0))
            m_thresh = float(fgcfg.get("motion_threshold", 2.0))
            for i in range(len(persons)):
                for j in range(i + 1, len(persons)):
                    a, b = persons[i], persons[j]
                    ref_h = max(1.0, (a.height_px + b.height_px) * 0.5)
                    dist_h = math.hypot(a.center[0] - b.center[0], a.center[1] - b.center[1]) / ref_h
                    if dist_h <= prox_f and (a.speed_hps + b.speed_hps) >= m_thresh:
                        close_fight = True
                        fight_ids = [a.track_id, b.track_id]
                        break
            fw = self._fight_windows.setdefault(camera_id, deque(maxlen=4))
            if not fw or timestamp - fw[-1][0] >= 1.0:
                fw.append((timestamp, close_fight))
            req_w = int(fgcfg.get("windows_required", 2))
            if sum(1 for _, hit in fw if hit) >= req_w and fight_ids:
                fw.clear()
                expl = {
                    "rule": "possible_fight",
                    "model": "pose_motion_window",
                    "windows_hit": req_w,
                    "track_ids": fight_ids,
                    "reason": f"Sustained high-intensity close interaction between persons {fight_ids} across {req_w} time windows.",
                }
                sev = str(fgcfg.get("severity", "high"))
                events.append({
                    "camera_id": camera_id,
                    "zone_id": None,
                    "event_type": "possible_fight",
                    "label": "Possible Fight",
                    "severity": sev,
                    "confidence": 0.64,
                    "track_ids": fight_ids,
                    "is_uncertain": True,
                    "explanation": expl,
                    "summary_text": build_summary_text("Possible Fight", camera_name, None, sev, expl, True),
                    "cooldown_key": f"fight:{camera_id}",
                    "timestamp": timestamp,
                })

        # 10 & 11. Bag ownership tracking for Abandoned Object + Possible Robbery
        abcfg = cfg.get("abandoned_object", {})
        rbcfg = cfg.get("possible_robbery", {})
        bag_owner_changed_recently = False
        robbery_bag_ids: list[int] = []

        for bag in bags:
            bkey = (camera_id, bag.track_id)
            nearest_owner: TrackState | None = None
            nearest_dist_h = 999.0
            for p in persons:
                d_h = math.hypot(bag.center[0] - p.center[0], bag.center[1] - p.center[1]) / max(1.0, p.height_px)
                if d_h < nearest_dist_h:
                    nearest_dist_h = d_h
                    nearest_owner = p

            if bkey not in self._bags:
                self._bags[bkey] = _BagState(
                    track_id=bag.track_id,
                    last_pos=bag.center,
                    still_since=timestamp,
                    last_owner_id=nearest_owner.track_id if (nearest_owner and nearest_dist_h <= 1.2) else None,
                )
            st = self._bags[bkey]
            moved = math.hypot(bag.center[0] - st.last_pos[0], bag.center[1] - st.last_pos[1])
            if moved > float(abcfg.get("max_move_px", 15.0)):
                st.last_pos = bag.center
                st.still_since = timestamp

            # Owner change detection
            if nearest_owner and nearest_dist_h <= 1.0:
                if st.last_owner_id is not None and st.last_owner_id != nearest_owner.track_id:
                    st.prev_owner_id = st.last_owner_id
                    st.owner_changed_ts = timestamp
                    bag_owner_changed_recently = True
                    robbery_bag_ids = [st.prev_owner_id, nearest_owner.track_id]
                st.last_owner_id = nearest_owner.track_id
                st.owner_away_since = None
            elif st.owner_away_since is None:
                st.owner_away_since = timestamp

            # 11. Abandoned object
            if abcfg.get("enabled", True):
                still_for = timestamp - st.still_since
                owner_away = nearest_owner is None or nearest_dist_h >= float(abcfg.get("owner_away_heights", 2.5))
                need_ab = float(abcfg.get("still_seconds", 30.0))
                if still_for >= need_ab and owner_away:
                    st.still_since = timestamp + 10.0
                    expl = {
                        "rule": "abandoned_object",
                        "model": "yolo_bytetrack_ownership",
                        "object_class": bag.class_name,
                        "still_seconds": round(still_for, 1),
                        "owner_distance_heights": round(nearest_dist_h, 2) if nearest_owner else None,
                        "reason": f"{bag.class_name.title()} #{bag.track_id} remained stationary for {still_for:.1f}s with no nearby owner.",
                    }
                    sev = str(abcfg.get("severity", "high"))
                    events.append({
                        "camera_id": camera_id,
                        "zone_id": None,
                        "event_type": "abandoned_object",
                        "label": f"Abandoned {bag.class_name.title()}",
                        "severity": sev,
                        "confidence": round(min(1.0, bag.confidence), 3),
                        "track_ids": [bag.track_id],
                        "is_uncertain": True,
                        "explanation": expl,
                        "summary_text": build_summary_text(f"Abandoned {bag.class_name.title()}", camera_name, None, sev, expl, True),
                        "cooldown_key": f"abandoned:{camera_id}:{bag.track_id}",
                        "timestamp": timestamp,
                    })

        # 10. Possible Robbery (combined rule: >=2 signals)
        if rbcfg.get("enabled", True) and len(persons) >= 2:
            signals: list[str] = []
            involved: set[int] = set(robbery_bag_ids)
            prox_rb = float(rbcfg.get("proximity_heights", 1.5))

            weapon_near = False
            for wp in weapons:
                if wp.linked_track_id is None:
                    continue
                holder = next((p for p in persons if p.track_id == wp.linked_track_id), None)
                if not holder:
                    continue
                for other in persons:
                    if other.track_id == holder.track_id:
                        continue
                    dh = math.hypot(holder.center[0] - other.center[0], holder.center[1] - other.center[1]) / max(1.0, other.height_px)
                    if dh <= prox_rb:
                        weapon_near = True
                        involved.update([holder.track_id, other.track_id])
            if weapon_near:
                signals.append("weapon_near_person")

            hands_raised_victim = any(any(h.raised for h in p.hands) for p in persons)
            if hands_raised_victim:
                signals.append("raised_hands")

            if bag_owner_changed_recently:
                signals.append("bag_changed_owner")

            sudden_flight = any(p.speed_hps >= float(rbcfg.get("flight_speed_heights_per_sec", 1.8)) for p in persons)
            if sudden_flight:
                signals.append("sudden_flight")

            need_sig = int(rbcfg.get("signals_required", 2))
            if len(signals) >= need_sig and (weapon_near or bag_owner_changed_recently):
                expl = {
                    "rule": "possible_robbery",
                    "model": "multi_signal_rule",
                    "signals": signals,
                    "signals_count": len(signals),
                    "signals_required": need_sig,
                    "reason": f"Combined robbery indicators triggered ({', '.join(signals)}). Requires human verification.",
                }
                sev = str(rbcfg.get("severity", "critical"))
                events.append({
                    "camera_id": camera_id,
                    "zone_id": None,
                    "event_type": "possible_robbery",
                    "label": "Possible Robbery",
                    "severity": sev,
                    "confidence": round(min(0.95, 0.45 + 0.15 * len(signals)), 3),
                    "track_ids": sorted(involved) or [p.track_id for p in persons[:2]],
                    "is_uncertain": True,
                    "explanation": expl,
                    "summary_text": build_summary_text("Possible Robbery", camera_name, None, sev, expl, True),
                    "cooldown_key": f"robbery:{camera_id}",
                    "timestamp": timestamp,
                })

        return events
