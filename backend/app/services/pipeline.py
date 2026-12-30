from __future__ import annotations

import asyncio
import json
import logging
import threading
import time
from collections import deque
from datetime import datetime, timezone
from typing import Any

import cv2
import numpy as np
from sqlalchemy.orm import Session

from app.core.config import config_manager
from app.db.database import SessionLocal
from app.db.models import Camera, ModelVersion, TrackRecord, Zone
from app.events.alerts.manager import AlertManager
from app.events.evidence.manager import EvidenceManager
from app.events.fusion.engine import SensorFusionEngine
from app.events.rules.engine import RuleEngine
from app.events.weapon_grouping import WeaponEpisodeTracker
from app.events.verifier.gemini_verifier import GeminiVerifier
from app.services.deep_analysis import DeepVideoAnalyzer
from app.services.trainer import ModelTrainerService
from app.vision.actions.recognizer import ActionRecognizer
from app.vision.anomaly.detector import AnomalyDetector
from app.vision.detect.yolo_detector import YoloDetector
from app.vision.face.analyzer import MediaPipeFaceAnalyzer
from app.vision.hands.analyzer import MediaPipeHandAnalyzer
from app.vision.overlay import render_overlay
from app.vision.pose.estimator import YoloPoseEstimator
from app.vision.sources.capture import VideoSourceWorker
from app.vision.track.bytetrack_tracker import ByteTrackTracker
from app.vision.types import FrameAnalysis, ModelHealth
from app.vision.weapons.detector import WeaponDetector

logger = logging.getLogger(__name__)


def _box_iou(a: tuple[float, float, float, float], b: tuple[float, float, float, float]) -> float:
    ix1, iy1 = max(a[0], b[0]), max(a[1], b[1])
    ix2, iy2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    if inter <= 0.0:
        return 0.0
    aa = max(0.0, a[2] - a[0]) * max(0.0, a[3] - a[1])
    ab = max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])
    return inter / max(1e-6, aa + ab - inter)


def suppress_conflicting_coco_detections(
    detections: list[Any],
    tracks: list[Any],
    weapons: list[Any],
    override_classes: set[str] | None = None,
    min_weapon_conf: float | None = None,
    iou_thresh: float | None = None,
) -> tuple[list[Any], list[Any]]:
    """When a confident weapon box overlaps a COCO 'cell phone' or 'remote' on the same object,
    suppress the misclassified COCO detection/track so the weapon label takes precedence.
    """
    if not weapons:
        return detections, tracks
    cfg = config_manager.get("models.weapons", {}) or {}
    targets = override_classes if override_classes is not None else set(
        str(c).lower() for c in (cfg.get("override_coco_classes") or ["cell phone", "remote"])
    )
    min_conf = float(min_weapon_conf if min_weapon_conf is not None else cfg.get("override_min_confidence", 0.45))
    min_iou = float(iou_thresh if iou_thresh is not None else cfg.get("override_iou_threshold", 0.35))

    strong_weapons = [w for w in weapons if float(w.confidence) >= min_conf]
    if not strong_weapons:
        return detections, tracks

    def _conflicts(class_name: str, bbox: tuple[float, float, float, float]) -> bool:
        if class_name.lower() not in targets:
            return False
        return any(_box_iou(bbox, w.bbox) >= min_iou for w in strong_weapons)

    kept_dets = [d for d in detections if not _conflicts(d.class_name, d.bbox)]
    kept_tracks = [t for t in tracks if not _conflicts(t.class_name, t.bbox)]
    return kept_dets, kept_tracks


class CameraPipeline:
    """Runs inference for a single camera separately from capture and web serving."""

    def __init__(
        self,
        camera_id: int,
        camera_name: str,
        source_type: str,
        source_uri: str,
        shared: "PipelineManager",
        detector_mode: str = "cctv",
        webcam_name: str = "",
        webcam_unique_id: str = "",
    ) -> None:
        self.camera_id = camera_id
        self.camera_name = camera_name
        self.source_type = source_type
        self.source_uri = source_uri
        self.detector_mode = detector_mode if detector_mode in {"cctv", "aerial"} else "cctv"
        self.webcam_name = (webcam_name or "").strip()
        self.webcam_unique_id = (webcam_unique_id or "").strip()
        self.shared = shared

        queue_size = int(config_manager.get("system.queue_size", 4))
        target_fps = float(config_manager.get("system.target_fps", 15))
        pre_s = float(config_manager.get("system.evidence_pre_seconds", 5))

        self.capture = VideoSourceWorker(
            camera_id=camera_id,
            source_type=source_type,
            source_uri=source_uri,
            queue_size=queue_size,
            target_fps=target_fps,
            pre_buffer_seconds=pre_s + 12.0,
            webcam_name=self.webcam_name,
            webcam_unique_id=self.webcam_unique_id,
        )
        self.tracker = ByteTrackTracker()
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None

        self._lock = threading.Lock()
        self.latest_jpeg: bytes | None = None
        self.latest_raw_frame: np.ndarray | None = None
        self.latest_analysis: dict[str, Any] | None = None
        self.heatmap_points: deque[tuple[float, float]] = deque(maxlen=5000)
        self.inference_latencies: deque[float] = deque(maxlen=120)
        self.fps: float = 0.0
        self.processed_frames: int = 0
        self.session_started_at: datetime = datetime.now(timezone.utc)
        self.peak_people_count: int = 0
        self.seen_track_ids: set[int] = set()
        self.seen_object_classes: set[str] = set()
        self.seen_weapons: set[str] = set()
        self.seen_weapon_stats: dict[str, dict[str, Any]] = {}
        self.weapon_tracker = WeaponEpisodeTracker(
            max_gap_s=5.0,
            live_mode=(source_type != "file"),
            live_window_s=3.0,
            dual_weapon_min_frames=10,
            close_margin_ratio=0.15,
        )
        self._last_seek_epoch: int = 0
        self._zones_cache: list[dict[str, Any]] = []
        self._zones_loaded_at: float = 0.0
        self._last_db_sync: float = 0.0
        self._last_track_save: float = 0.0

        # Feature 1: Live Gemini Camera Check (OFF by default, zero saved snapshots)
        self._live_gemini_lock = threading.Lock()
        self.live_gemini_enabled: bool = False
        self.live_gemini_interval_s: float = float(config_manager.get("models.gemini_verifier.live_check_interval_seconds", 15))
        self.live_gemini_cooldown_s: float = float(config_manager.get("models.gemini_verifier.live_check_cooldown_seconds", 12))
        self._live_gemini_burst: deque[np.ndarray] = deque(maxlen=8)
        self._live_gemini_last_sample_ts: float = 0.0
        self._live_gemini_last_check_ts: float = 0.0
        self._live_gemini_inflight: bool = False
        self._live_gemini_prev_person_ids: set[int] = set()
        self._live_gemini_prev_weapon_count: int = 0
        self._live_gemini_state: dict[str, Any] = {
            "enabled": False,
            "status": "off",
            "display": "Off",
            "sending": False,
            "trigger_reason": None,
            "last_checked_at": None,
            "persons": [],
            "disagreements_count": 0,
            "summary": "",
            "reason": "",
            "frames_sent": 0,
            "latency_ms": None,
            "interval_s": self.live_gemini_interval_s,
            "cooldown_s": self.live_gemini_cooldown_s,
        }

    def set_live_gemini(
        self,
        enabled: bool,
        interval_s: float | None = None,
        cooldown_s: float | None = None,
    ) -> dict[str, Any]:
        with self._live_gemini_lock:
            self.live_gemini_enabled = bool(enabled)
            if interval_s is not None:
                self.live_gemini_interval_s = max(5.0, min(300.0, float(interval_s)))
            if cooldown_s is not None:
                self.live_gemini_cooldown_s = max(5.0, min(300.0, float(cooldown_s)))
            self._live_gemini_state["enabled"] = self.live_gemini_enabled
            self._live_gemini_state["interval_s"] = self.live_gemini_interval_s
            self._live_gemini_state["cooldown_s"] = self.live_gemini_cooldown_s
            if not self.live_gemini_enabled:
                self._live_gemini_burst.clear()
                self._live_gemini_prev_person_ids.clear()
                self._live_gemini_prev_weapon_count = 0
                self._live_gemini_state["status"] = "off"
                self._live_gemini_state["display"] = "Off"
                self._live_gemini_state["sending"] = False
                self._live_gemini_state["reason"] = ""
            else:
                self._live_gemini_state["status"] = "idle"
                self._live_gemini_state["display"] = "Sending frames to Gemini"
                self._live_gemini_last_check_ts = 0.0
        snap = self.get_live_gemini_state()
        self.shared.ws_hub.broadcast("live_gemini", {"camera_id": self.camera_id, **snap})
        return snap

    def get_live_gemini_state(self) -> dict[str, Any]:
        quota = self.shared.gemini_verifier.quota_snapshot() if self.shared.gemini_verifier else {
            "calls_used": 0,
            "daily_limit": 0,
            "remaining_calls": 0,
        }
        with self._live_gemini_lock:
            return {
                **self._live_gemini_state,
                "persons": list(self._live_gemini_state.get("persons") or []),
                **quota,
            }

    def _maybe_trigger_live_gemini(
        self,
        frame: np.ndarray,
        persons: list[Any],
        weapons: list[Any],
        raw_weapon_candidates: list[dict[str, Any]],
    ) -> None:
        if not self.live_gemini_enabled or self.shared.gemini_verifier is None:
            return
        now = time.monotonic()
        # Sample short in-memory burst (never every frame, max ~3 fps)
        if now - self._live_gemini_last_sample_ts >= 0.35:
            self._live_gemini_last_sample_ts = now
            self._live_gemini_burst.append(frame.copy())

        cur_person_ids = {int(p.track_id) for p in persons}
        cur_weapon_cnt = len(weapons) + sum(1 for r in raw_weapon_candidates if float(r.get("confidence", 0.0)) >= 0.25)

        new_person = bool(cur_person_ids - self._live_gemini_prev_person_ids)
        weapon_appeared = cur_weapon_cnt > 0 and cur_weapon_cnt > self._live_gemini_prev_weapon_count
        interval_due = (bool(cur_person_ids) or cur_weapon_cnt > 0) and (
            (now - self._live_gemini_last_check_ts) >= self.live_gemini_interval_s
        )

        self._live_gemini_prev_person_ids = cur_person_ids
        self._live_gemini_prev_weapon_count = cur_weapon_cnt

        trigger_reason: str | None = None
        if weapon_appeared:
            trigger_reason = "possible weapon appeared"
        elif new_person:
            trigger_reason = "person appeared"
        elif interval_due:
            trigger_reason = "periodic interval"

        if not trigger_reason:
            return

        with self._live_gemini_lock:
            if self._live_gemini_inflight:
                return
            if (now - self._live_gemini_last_check_ts) < self.live_gemini_cooldown_s:
                return
            if len(self._live_gemini_burst) == 0:
                return
            self._live_gemini_inflight = True
            self._live_gemini_last_check_ts = now
            self._live_gemini_state["status"] = "sending"
            self._live_gemini_state["display"] = "Sending frames to Gemini"
            self._live_gemini_state["sending"] = True
            self._live_gemini_state["trigger_reason"] = trigger_reason
            burst_frames = list(self._live_gemini_burst)

        # Build local per-person summary for side-by-side comparison
        weapon_by_track: dict[int, str] = {}
        for w in weapons:
            if w.linked_track_id is not None:
                weapon_by_track[int(w.linked_track_id)] = str(w.class_name)
        local_persons = [
            {
                "track_id": int(p.track_id),
                "local_weapon": weapon_by_track.get(int(p.track_id), "none"),
                "activity": str(p.activity or "unknown"),
            }
            for p in persons
        ]

        # Broadcast sending state immediately
        self.shared.ws_hub.broadcast("live_gemini", {"camera_id": self.camera_id, **self.get_live_gemini_state()})

        def _worker() -> None:
            try:
                refs = None
                mem_fn = getattr(self.shared, "get_trainer_memory_refs", None)
                if callable(mem_fn):
                    try:
                        refs = mem_fn(limit=3)
                    except Exception:
                        refs = None
                res = self.shared.gemini_verifier.check_live_burst(
                    frames=burst_frames,
                    local_persons=local_persons,
                    trigger_reason=trigger_reason,
                    cooldown_key=f"live_cam:{self.camera_id}",
                    cooldown_seconds=self.live_gemini_cooldown_s,
                    reference_examples=refs,
                )
                with self._live_gemini_lock:
                    self._live_gemini_inflight = False
                    if not self.live_gemini_enabled:
                        return
                    if res.get("status") == "cooldown":
                        self._live_gemini_state["sending"] = False
                        self._live_gemini_state["status"] = "idle"
                        self._live_gemini_state["display"] = "Sending frames to Gemini"
                        self._live_gemini_state["reason"] = res.get("reason", "")
                    else:
                        self._live_gemini_state.update({
                            "status": res.get("status", "unavailable"),
                            "display": res.get("display", "AI unavailable"),
                            "sending": False,
                            "last_checked_at": datetime.now(timezone.utc).isoformat(),
                            "persons": res.get("persons", []),
                            "disagreements_count": int(res.get("disagreements_count", 0)),
                            "summary": res.get("summary", ""),
                            "reason": res.get("reason", ""),
                            "frames_sent": int(res.get("frames_sent", 0)),
                            "latency_ms": res.get("latency_ms"),
                        })
                self.shared.ws_hub.broadcast("live_gemini", {"camera_id": self.camera_id, **self.get_live_gemini_state()})
            except Exception as exc:
                logger.warning("Live Gemini worker failed for camera %s: %s", self.camera_id, exc)
                with self._live_gemini_lock:
                    self._live_gemini_inflight = False
                    self._live_gemini_state.update({
                        "status": "unavailable",
                        "display": "AI unavailable",
                        "sending": False,
                        "reason": f"Error: {type(exc).__name__}",
                    })
                self.shared.ws_hub.broadcast("live_gemini", {"camera_id": self.camera_id, **self.get_live_gemini_state()})

        threading.Thread(
            target=_worker,
            name=f"live-gemini-{self.camera_id}",
            daemon=True,
        ).start()

    def start(self) -> None:
        self.capture.start()
        self._stop.clear()
        self._thread = threading.Thread(target=self._run, name=f"cam-inf-{self.camera_id}", daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        self.capture.stop()
        if self._thread and self._thread.is_alive():
            self._thread.join(timeout=3.0)

    def refresh_zones(self) -> None:
        self._zones_loaded_at = 0.0

    def _get_zones(self) -> list[dict[str, Any]]:
        now = time.monotonic()
        if now - self._zones_loaded_at < 3.0:
            return self._zones_cache
        db = SessionLocal()
        try:
            zones = db.query(Zone).filter(Zone.camera_id == self.camera_id).all()
            self._zones_cache = [
                {
                    "id": z.id,
                    "name": z.name,
                    "zone_type": z.zone_type,
                    "polygon_json": z.polygon_json,
                    "color": z.color,
                    "enabled": z.enabled,
                    "overrides_json": z.overrides_json,
                    "schedules": [
                        {
                            "days_of_week": s.days_of_week,
                            "start_time": s.start_time,
                            "end_time": s.end_time,
                            "enabled": s.enabled,
                        }
                        for s in z.schedules
                    ],
                }
                for z in zones
            ]
            self._zones_loaded_at = now
        finally:
            db.close()
        return self._zones_cache

    def _serialize_analysis(self, a: FrameAnalysis) -> dict[str, Any]:
        return {
            "camera_id": a.camera_id,
            "timestamp": a.timestamp,
            "frame_index": a.frame_index,
            "width": a.width,
            "height": a.height,
            "fps": a.fps,
            "inference_ms": round(a.inference_ms, 1),
            "crowd_count": a.crowd_count,
            "mean_speed": round(a.mean_speed, 3),
            "anomaly_score": a.anomaly_score,
            "status": self.capture.status,
            "last_error": self.capture.last_error,
            "playback": self.capture.timeline_state(),
            "tracks": [
                {
                    "track_id": t.track_id,
                    "class_name": t.class_name,
                    "bbox": [round(v, 1) for v in t.bbox],
                    "confidence": t.confidence,
                    "speed_hps": t.speed_hps,
                    "direction_deg": t.direction_deg,
                    "activity": t.activity,
                    "in_zones": t.in_zones,
                    "entry_direction": t.entry_direction,
                    "has_pose": t.pose is not None,
                    "torso_angle_deg": t.pose.torso_angle_deg if t.pose else None,
                    "hands_count": len(t.hands),
                    "hands_raised": any(h.raised for h in t.hands),
                    "nearby_objects": sorted({o for h in t.hands for o in h.nearby_objects}),
                    "face_status": t.face.status if t.face else "not visible",
                    "head_direction": t.face.head_direction if t.face else "not visible",
                    "face_covered": t.face.covered if t.face else False,
                }
                for t in a.tracks
            ],
            "weapons": [
                {
                    "class_name": w.class_name,
                    "group_type": w.group_type,
                    "length_class": w.length_class,
                    "confidence": w.confidence,
                    "object_id": w.object_id,
                    "linked_track_id": w.linked_track_id,
                    "linked_hand": w.linked_hand,
                    "source_model": w.source_model,
                    "consecutive_hits": w.consecutive_hits,
                    "window_size": w.window_size,
                    "class_scores": w.class_scores,
                    "review_required": w.review_required,
                }
                for w in a.weapons
            ],
            "raw_weapon_candidates": a.raw_weapon_candidates,
            "events": a.events,
            "live_gemini": self.get_live_gemini_state(),
        }

    def render_frame_jpeg(
        self,
        show_boxes: bool = True,
        show_ids: bool = True,
        show_skeleton: bool = True,
        show_hands: bool = True,
        show_zones: bool = True,
        show_trails: bool = True,
        blur_faces: bool | None = None,
    ) -> bytes | None:
        with self._lock:
            raw = self.latest_raw_frame
            analysis_obj = getattr(self, "_latest_analysis_obj", None)
        # For live webcams/RTSP, draw the latest detections onto the NEWEST real-time camera
        # frame (decoupled from slow inference) so video plays with near-zero delay!
        if self.source_type != "file" and self.capture.latest_live_frame is not None:
            raw = self.capture.latest_live_frame
        if raw is None:
            return None
        use_blur = bool(config_manager.get("system.privacy_blur_faces", False)) if blur_faces is None else blur_faces
        if analysis_obj is None:
            overlay_img = raw
        else:
            overlay_img = render_overlay(
                raw,
                analysis_obj,
                zones=self._get_zones(),
                show_boxes=show_boxes,
                show_ids=show_ids,
                show_skeleton=show_skeleton,
                show_hands=show_hands,
                show_zones=show_zones,
                show_trails=show_trails,
                blur_faces=use_blur,
            )
        quality = int(config_manager.get("system.jpeg_quality", 75))
        ok, buf = cv2.imencode(".jpg", overlay_img, [int(cv2.IMWRITE_JPEG_QUALITY), quality])
        return buf.tobytes() if ok else None

    def _run(self) -> None:
        fps_t0 = time.monotonic()
        fps_cnt = 0
        while not self._stop.is_set():
            pkt = self.capture.get_latest(timeout=0.15)
            now_mono = time.monotonic()
            if pkt is None:
                # Periodically update offline camera status in DB
                if now_mono - self._last_db_sync > 3.0:
                    self._sync_camera_status()
                continue

            frame_skip = max(1, int(config_manager.get("system.frame_skip", 1)))
            if frame_skip > 1 and (pkt.frame_index % frame_skip != 0):
                continue

            t0 = time.perf_counter()
            frame = pkt.frame
            zones = self._get_zones()

            # On seek or A-B loop wrap, reset tracker so boxes & IDs stay cleanly synced to the jumped frame
            if pkt.seek_epoch != self._last_seek_epoch:
                self._last_seek_epoch = pkt.seek_epoch
                self.tracker = ByteTrackTracker()
                self.shared.weapons.reset_camera(self.camera_id)

            # Pipeline order: detect -> track -> pose -> hands/face -> weapon link -> override cell phone -> action -> anomaly -> rules -> alerts
            active_detector = self.shared.aerial_detector if self.detector_mode == "aerial" else self.shared.detector
            detections = active_detector.detect(frame)
            tracks = self.tracker.update(frame, detections, pkt.timestamp)
            if self.detector_mode == "aerial":
                weapons = []
                raw_weapon_candidates = []
                action_events = []
                anomaly_score = None
            else:
                self.shared.pose.estimate(frame, tracks)
                self.shared.hands.analyze(frame, tracks, detections)
                self.shared.face.analyze(frame, tracks)
                raw_weapon_candidates = []
                weapons = self.shared.weapons.detect(
                    frame,
                    detections,
                    tracks,
                    camera_id=self.camera_id,
                    raw_out=raw_weapon_candidates,
                )
                # Verify every COCO 'cell phone' / 'remote' crop with the weapon model (and optional async Gemini)
                # Never leave an ambiguous hand-held suspect labeled 'cell phone'!
                cfg_w = config_manager.get("models.weapons", {}) or {}
                ovr_conf = float(cfg_w.get("override_min_confidence", 0.45))
                suspect_classes = set(str(c).lower() for c in (cfg_w.get("override_coco_classes") or ["cell phone", "remote"]))
                crop_cache: dict[tuple[int, int, int, int], Any] = {}
                for obj_list in (detections, tracks):
                    for obj in obj_list:
                        if obj.class_name.lower() not in suspect_classes:
                            continue
                        bkey = tuple(int(round(v / 8.0)) for v in obj.bbox)
                        if bkey in crop_cache:
                            crop_hit = crop_cache[bkey]
                        else:
                            crop_hit = self.shared.weapons.inspect_crop_for_weapon(frame, obj.bbox, min_conf=0.12)
                            crop_cache[bkey] = crop_hit
                        if crop_hit is None:
                            continue
                        wc_name, wc_grp, wc_len, wc_conf, wc_box = crop_hit
                        if wc_conf >= ovr_conf:
                            obj.class_name = wc_name
                            # Ensure weapon candidate list carries the confirmed firearm/weapon for Critical alert
                            if not any(_box_iou(wc_box, w.bbox) >= 0.35 for w in weapons):
                                tid_link, hand_link = self.shared.weapons._link_to_person(wc_box, tracks)
                                from app.vision.types import WeaponCandidate
                                weapons.append(
                                    WeaponCandidate(
                                        bbox=wc_box,
                                        class_name=wc_name,
                                        group_type=wc_grp,
                                        length_class=wc_len,
                                        confidence=round(wc_conf, 4),
                                        linked_track_id=tid_link,
                                        linked_hand=hand_link or "hand_crop_verify",
                                        source_model="weapon_crop_verify",
                                        consecutive_hits=self.shared.weapons.frames_required,
                                        window_size=self.shared.weapons.window_frames,
                                        review_required=False,
                                    )
                                )
                        else:
                            obj.class_name = "possible weapon - review"
                        # Send a few weapon-candidate crops asynchronously to Gemini even before an alert fires
                        x1, y1, x2, y2 = [max(0, int(v)) for v in obj.bbox]
                        fh, fw = frame.shape[:2]
                        crop_img = frame[max(0, y1 - 24):min(fh, y2 + 24), max(0, x1 - 24):min(fw, x2 + 24)]
                        if crop_img.size > 0 and self.shared.gemini_verifier is not None:
                            # Stable per-(camera, class) cooldown key so flickering track IDs never spam Gemini
                            ckey = f"cand:{self.camera_id}:{wc_name}"
                            self.shared.gemini_verifier.verify_weapon_candidate_async(
                                candidate_key=ckey,
                                label=f"possible {wc_name} (suspected from cell phone crop)",
                                crop_frame=crop_img,
                            )

                # Override misclassified COCO "cell phone"/"remote" overlapping a confident weapon on the same object
                detections, tracks = suppress_conflicting_coco_detections(detections, tracks, weapons)
                action_events = self.shared.actions.evaluate(self.camera_id, tracks, pkt.timestamp, weapons=weapons)

            persons = [t for t in tracks if t.class_name in {"person", "pedestrian", "people"}]
            mean_speed = (sum(p.speed_hps for p in persons) / len(persons)) if persons else 0.0
            raised_cnt = sum(1 for p in persons if any(h.raised for h in p.hands))
            if self.detector_mode != "aerial":
                anomaly_score = self.shared.anomaly.score(
                    self.camera_id,
                    [float(len(persons)), float(mean_speed), float(max((p.speed_hps for p in persons), default=0.0)), float(len(weapons)), float(raised_cnt)],
                )

            # Enforce ONE winning weapon per person (whole video for uploads; last 3s + hysteresis for live).
            # Never append duplicate episodes on looped video replays.
            if pkt.is_replay:
                physical_weapon_map: dict[int, dict[str, Any]] = {}
            else:
                physical_weapon_map = self.weapon_tracker.update(
                    weapons,
                    timestamp=pkt.timestamp,
                    media_time_s=pkt.media_time_s,
                    frame_index=pkt.frame_index,
                )
            # Replace losing label on the video box overlay and downstream state;
            # raw_weapon_candidates keeps the unmodified detector debug output.
            for wp in weapons:
                ep = physical_weapon_map.get(id(wp))
                if ep is not None:
                    wp.class_name = str(ep["type"])
                    wp.group_type = "firearm" if ep["type"] == "Gun" else ("sharp" if ep["type"] in {"Knife", "Scissors", "Axe"} else wp.group_type)
                    wp.review_required = bool(ep["review_required"])
                    wp.confidence = float(ep["best_confidence"])
                    if ep.get("holder_id") is not None:
                        wp.linked_track_id = int(ep["holder_id"])

            rule_events = self.shared.rules.evaluate(
                camera_id=self.camera_id,
                camera_name=self.camera_name,
                frame_w=pkt.width,
                frame_h=pkt.height,
                tracks=tracks,
                weapons=weapons,
                zones=zones,
                timestamp=pkt.timestamp,
                physical_weapon_map=physical_weapon_map,
            )
            all_events = action_events + rule_events

            if anomaly_score is not None and anomaly_score >= self.shared.anomaly.threshold:
                all_events.append({
                    "camera_id": self.camera_id,
                    "zone_id": None,
                    "event_type": "anomaly",
                    "label": "Possible Unusual Activity",
                    "severity": "medium",
                    "confidence": anomaly_score,
                    "track_ids": [p.track_id for p in persons],
                    "is_uncertain": True,
                    "explanation": {
                        "rule": "lstm_autoencoder",
                        "model": "lstm_autoencoder",
                        "anomaly_score": anomaly_score,
                        "threshold": self.shared.anomaly.threshold,
                        "reason": f"LSTM autoencoder reconstruction score {anomaly_score:.2f} exceeded adaptive threshold {self.shared.anomaly.threshold:.2f}.",
                    },
                    "summary_text": f"Review required: Possible Unusual Activity (MEDIUM) on {self.camera_name}. Anomaly score {anomaly_score:.2f} > {self.shared.anomaly.threshold:.2f}.",
                    "cooldown_key": f"anomaly:{self.camera_id}",
                    "timestamp": pkt.timestamp,
                })

            for p in persons:
                self.heatmap_points.append((round(p.foot_point[0] / max(1, pkt.width), 3), round(p.foot_point[1] / max(1, pkt.height), 3)))
            if len(persons) > self.peak_people_count:
                self.peak_people_count = len(persons)
            for tr in tracks:
                self.seen_track_ids.add(tr.track_id)
                self.seen_object_classes.add(tr.class_name)
            # Sync single-entry-per-person weapon stats from episode tracker
            self.seen_weapon_stats = {}
            self.seen_weapons = set()
            for ep_dict in self.weapon_tracker.snapshot(now_ts=pkt.timestamp):
                wkey = f"phys:{ep_dict['group_id']}"
                self.seen_weapons.add(wkey)
                self.seen_weapon_stats[wkey] = {k: v for k, v in ep_dict.items() if k != "_episode_ids"}

            # Stamp media timestamp on events so reports can seek straight to each moment
            if pkt.media_time_s is not None:
                for ev in all_events:
                    expl = dict(ev.get("explanation") or {})
                    expl["media_time_s"] = round(float(pkt.media_time_s), 2)
                    ev["explanation"] = expl

            inf_ms = (time.perf_counter() - t0) * 1000.0
            self.inference_latencies.append(inf_ms)
            self.processed_frames += 1
            fps_cnt += 1
            elapsed = time.monotonic() - fps_t0
            if elapsed >= 1.0:
                self.fps = round(fps_cnt / elapsed, 2)
                fps_t0 = time.monotonic()
                fps_cnt = 0

            analysis = FrameAnalysis(
                camera_id=self.camera_id,
                timestamp=pkt.timestamp,
                frame_index=pkt.frame_index,
                width=pkt.width,
                height=pkt.height,
                fps=self.fps,
                inference_ms=inf_ms,
                detections=detections,
                tracks=tracks,
                weapons=weapons,
                raw_weapon_candidates=raw_weapon_candidates,
                crowd_count=len(persons),
                mean_speed=mean_speed,
                anomaly_score=anomaly_score,
                events=[{"event_type": e["event_type"], "label": e["label"], "severity": e["severity"]} for e in all_events],
            )

            blur_faces = bool(config_manager.get("system.privacy_blur_faces", False))
            overlay_img = render_overlay(frame, analysis, zones=zones, blur_faces=blur_faces)
            ok, jpg = cv2.imencode(".jpg", overlay_img, [int(cv2.IMWRITE_JPEG_QUALITY), int(config_manager.get("system.jpeg_quality", 75))])

            serialized = self._serialize_analysis(analysis)
            with self._lock:
                self.latest_raw_frame = frame
                self._latest_analysis_obj = analysis
                if ok:
                    self.latest_jpeg = jpg.tobytes()
                self.latest_analysis = serialized

            self.shared.broadcast_detection(serialized)

            # Feature 1: Live Gemini async burst check (never every frame, zero saved live snapshots)
            if not pkt.is_replay:
                self._maybe_trigger_live_gemini(frame, persons, weapons, raw_weapon_candidates)

            # Persist events/alerts ONLY on fresh frames; NEVER duplicate alerts/evidence on loop/replay
            if all_events and not pkt.is_replay:
                db = SessionLocal()
                try:
                    for ev in all_events:
                        self.shared.alert_manager.process_event(
                            db=db,
                            event=ev,
                            frame=overlay_img,
                            get_buffer_fn=self.capture.get_buffer_snapshot,
                            fps=max(5.0, self.capture.fps or 10.0),
                        )
                finally:
                    db.close()

            # Periodically save summarized tracks & camera status
            if now_mono - self._last_track_save > 5.0 and tracks:
                self._save_tracks(tracks)
                self._last_track_save = now_mono
            if now_mono - self._last_db_sync > 3.0:
                self._sync_camera_status()

    def _save_tracks(self, tracks) -> None:
        db = SessionLocal()
        try:
            for t in tracks:
                rec = (
                    db.query(TrackRecord)
                    .filter(TrackRecord.camera_id == self.camera_id, TrackRecord.track_id == t.track_id)
                    .first()
                )
                now_dt = datetime.fromtimestamp(t.last_seen, tz=timezone.utc)
                traj = [[p[0], p[1]] for p in t.trajectory[-20:]]
                if rec:
                    rec.last_seen = now_dt
                    rec.max_speed = max(rec.max_speed, t.speed_hps)
                    rec.last_activity = t.activity
                    rec.trajectory_json = traj
                else:
                    db.add(
                        TrackRecord(
                            camera_id=self.camera_id,
                            track_id=t.track_id,
                            class_name=t.class_name,
                            first_seen=datetime.fromtimestamp(t.first_seen, tz=timezone.utc),
                            last_seen=now_dt,
                            max_speed=t.speed_hps,
                            last_activity=t.activity,
                            trajectory_json=traj,
                        )
                    )
            db.commit()
        except Exception:
            db.rollback()
        finally:
            db.close()

    def _sync_camera_status(self) -> None:
        self._last_db_sync = time.monotonic()
        db = SessionLocal()
        try:
            cam = db.query(Camera).filter(Camera.id == self.camera_id).first()
            if cam:
                cam.status = self.capture.status
                cam.fps = self.fps
                cam.width = self.capture.width
                cam.height = self.capture.height
                if self.capture.last_frame_time > 0:
                    cam.last_seen_at = datetime.fromtimestamp(self.capture.last_frame_time, tz=timezone.utc)
                db.commit()
        except Exception:
            db.rollback()
        finally:
            db.close()


class WSHub:
    """Thread-safe WebSocket broadcast hub for alerts, detections, and sensor updates."""

    def __init__(self) -> None:
        self._loop: asyncio.AbstractEventLoop | None = None
        self._clients: set[Any] = set()

    def bind_loop(self, loop: asyncio.AbstractEventLoop) -> None:
        self._loop = loop

    async def register(self, ws: Any) -> None:
        await ws.accept()
        self._clients.add(ws)

    def unregister(self, ws: Any) -> None:
        self._clients.discard(ws)

    def broadcast(self, channel: str, payload: dict[str, Any]) -> None:
        if not self._loop or not self._clients:
            return
        msg = json.dumps({"channel": channel, "data": payload}, default=str)
        asyncio.run_coroutine_threadsafe(self._send_all(msg), self._loop)

    async def _send_all(self, msg: str) -> None:
        dead = []
        for ws in list(self._clients):
            try:
                await ws.send_text(msg)
            except Exception:
                dead.append(ws)
        for ws in dead:
            self._clients.discard(ws)


class PipelineManager:
    def __init__(self) -> None:
        self.ws_hub = WSHub()
        self.detector = YoloDetector()
        self.aerial_detector = YoloDetector(
            model_path=str(config_manager.get("models.aerial_detector.path", "ml/models/visdrone.pt")),
            config_key="models.aerial_detector",
            model_key="aerial_detector",
            source_tag="visdrone",
        )
        self.pose = YoloPoseEstimator()
        self.hands = MediaPipeHandAnalyzer()
        self.face = MediaPipeFaceAnalyzer()
        self.weapons = WeaponDetector(proxy_yolo_model=self.detector._model)
        self.actions = ActionRecognizer()
        self.anomaly = AnomalyDetector()
        self.fusion = SensorFusionEngine()
        self.rules = RuleEngine()
        self.evidence = EvidenceManager()
        self.deep_analyzer = DeepVideoAnalyzer(self)
        self.trainer = ModelTrainerService(self)
        self.gemini_verifier = GeminiVerifier()
        self.alert_manager = AlertManager(
            evidence_manager=self.evidence,
            fusion_engine=self.fusion,
            on_alert_callback=lambda payload: self.ws_hub.broadcast("alert", payload),
            gemini_verifier=self.gemini_verifier,
            on_ai_review_callback=lambda payload: self.ws_hub.broadcast("alert_ai_review", payload),
        )
        self.pipelines: dict[int, CameraPipeline] = {}
        self._lock = threading.Lock()
        self._last_det_broadcast: dict[int, float] = {}

    def broadcast_detection(self, payload: dict[str, Any]) -> None:
        cid = int(payload.get("camera_id", 0))
        now = time.monotonic()
        if now - self._last_det_broadcast.get(cid, 0.0) < 0.25:
            return
        self._last_det_broadcast[cid] = now
        self.ws_hub.broadcast("detection", payload)

    def start_enabled_cameras(self) -> None:
        db = SessionLocal()
        try:
            self.sync_model_statuses(db)
            cams = db.query(Camera).filter(Camera.enabled.is_(True)).all()
            for cam in cams:
                ident = (cam.calibration_json or {}).get("webcam_identity") or {}
                self.start_camera(
                    cam.id,
                    cam.name,
                    cam.source_type,
                    cam.source_uri,
                    getattr(cam, "detector_mode", "cctv"),
                    webcam_name=str(ident.get("name") or ""),
                    webcam_unique_id=str(ident.get("unique_id") or ""),
                )
        finally:
            db.close()

    def start_camera(
        self,
        camera_id: int,
        name: str,
        source_type: str,
        source_uri: str,
        detector_mode: str = "cctv",
        webcam_name: str = "",
        webcam_unique_id: str = "",
    ) -> None:
        with self._lock:
            existing = self.pipelines.get(camera_id)
            if existing:
                existing.stop()
                self.weapons.reset_camera(camera_id)
            p = CameraPipeline(
                camera_id,
                name,
                source_type,
                source_uri,
                self,
                detector_mode=detector_mode,
                webcam_name=webcam_name,
                webcam_unique_id=webcam_unique_id,
            )
            self.pipelines[camera_id] = p
            p.start()

    def active_webcam_info(self) -> dict[int, dict[str, Any]]:
        out: dict[int, dict[str, Any]] = {}
        with self._lock:
            for p in self.pipelines.values():
                if p.source_type == "webcam" and p.capture.active_device_index is not None:
                    out[int(p.capture.active_device_index)] = {
                        "camera_id": p.camera_id,
                        "name": p.webcam_name or p.camera_name,
                        "unique_id": p.webcam_unique_id,
                        "width": p.capture.width,
                        "height": p.capture.height,
                    }
        return out

    def stop_camera(self, camera_id: int) -> None:
        with self._lock:
            existing = self.pipelines.pop(camera_id, None)
            if existing:
                existing.stop()
            self.weapons.reset_camera(camera_id)

    def stop_all(self) -> None:
        with self._lock:
            for p in list(self.pipelines.values()):
                p.stop()
                self.weapons.reset_camera(p.camera_id)
            self.pipelines.clear()

    def refresh_zones(self, camera_id: int) -> None:
        p = self.pipelines.get(camera_id)
        if p:
            p.refresh_zones()

    def get_model_healths(self) -> list[ModelHealth]:
        return [
            self.detector.health(),
            self.aerial_detector.health(),
            ByteTrackTracker().health(),
            self.pose.health(),
            self.hands.health(),
            self.face.health(),
            self.weapons.health(),
            self.actions.health(),
            self.anomaly.health(),
            self.fusion.health(),
            self.gemini_verifier.health(),
        ]

    def sync_model_statuses(self, db: Session) -> None:
        for mh in self.get_model_healths():
            rec = db.query(ModelVersion).filter(ModelVersion.model_key == mh.model_key).first()
            if rec:
                rec.provider = mh.provider
                rec.version = mh.version
                rec.file_path = mh.file_path
                rec.status = mh.status
                rec.details = mh.details
                rec.metrics_json = {**(rec.metrics_json or {}), **(mh.metrics or {})}
            else:
                db.add(
                    ModelVersion(
                        model_key=mh.model_key,
                        provider=mh.provider,
                        version=mh.version,
                        file_path=mh.file_path,
                        status=mh.status,
                        details=mh.details,
                        metrics_json=mh.metrics or {},
                        is_active=True,
                    )
                )
        db.commit()

    def get_combined_heatmap(self) -> list[list[float]]:
        pts: list[list[float]] = []
        for p in list(self.pipelines.values()):
            pts.extend([[x, y] for x, y in list(p.heatmap_points)[-500:]])
        return pts

    def get_trainer_memory_refs(self, query_text: str = "", limit: int = 3) -> list[dict[str, Any]]:
        try:
            return self.trainer.get_memory_refs(query_text=query_text, limit=limit)
        except Exception:
            return []

    def reload_config(self) -> None:
        self.detector.reload_config()
        self.aerial_detector.reload_config()

    def reload_aerial_detector(self) -> None:
        self.aerial_detector = YoloDetector(
            model_path=str(config_manager.get("models.aerial_detector.path", "ml/models/visdrone.pt")),
            config_key="models.aerial_detector",
            model_key="aerial_detector",
            source_tag="visdrone",
        )


pipeline_manager = PipelineManager()
