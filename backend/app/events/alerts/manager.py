from __future__ import annotations

import logging
import time
import uuid
from datetime import datetime, timedelta, timezone
from typing import Any, Callable

import numpy as np
from sqlalchemy.orm import Session, joinedload

from app.core.config import config_manager
from app.db.models import Alert, Camera, EventRecord, SensorReading
from app.events.evidence.manager import EvidenceManager
from app.events.fusion.engine import SensorFusionEngine

logger = logging.getLogger(__name__)


class AlertManager:
    """Handles cooldown deduplication, sensor fusion, cross-camera correlation, persistence & evidence."""

    def __init__(
        self,
        evidence_manager: EvidenceManager,
        fusion_engine: SensorFusionEngine,
        on_alert_callback: Callable[[dict[str, Any]], None] | None = None,
        gemini_verifier: Any | None = None,
        on_ai_review_callback: Callable[[dict[str, Any]], None] | None = None,
    ) -> None:
        self.evidence_manager = evidence_manager
        self.fusion_engine = fusion_engine
        self.on_alert_callback = on_alert_callback
        self.gemini_verifier = gemini_verifier
        self.on_ai_review_callback = on_ai_review_callback
        self._last_fired: dict[str, float] = {}

    def process_event(
        self,
        db: Session,
        event: dict[str, Any],
        frame: np.ndarray | None = None,
        get_buffer_fn: Callable[[float | None], list[tuple[float, np.ndarray]]] | None = None,
        fps: float = 10.0,
    ) -> Alert | None:
        now_ts = float(event.get("timestamp", time.time()))
        cooldown_key = str(event.get("cooldown_key") or f"{event['event_type']}:{event['camera_id']}")
        cooldown_s = float(config_manager.get("system.alert_cooldown_seconds", 20))
        is_weapon_event = event.get("event_type") == "weapon_held"

        if not is_weapon_event:
            last = self._last_fired.get(cooldown_key)
            if last is not None and (now_ts - last) < cooldown_s:
                return None
            self._last_fired[cooldown_key] = now_ts

        camera_id = int(event["camera_id"])
        cam = db.query(Camera).filter(Camera.id == camera_id).first()
        zone_group = cam.zone_group if cam else "default"

        # Pull recent sensor readings matching zone_group or camera_id
        window_s = float(config_manager.get("models.sensor_fusion.time_window_seconds", 10))
        cutoff = datetime.now(timezone.utc) - timedelta(seconds=window_s)
        readings = (
            db.query(SensorReading)
            .filter(
                SensorReading.timestamp >= cutoff,
                (SensorReading.camera_id == camera_id) | (SensorReading.zone_name == zone_group),
            )
            .order_by(SensorReading.timestamp.desc())
            .limit(20)
            .all()
        )
        reading_dicts = [
            {
                "id": r.id,
                "sensor_id": r.sensor_id,
                "zone_name": r.zone_name,
                "motion_detected": r.motion_detected,
                "distance_cm": r.distance_cm,
                "is_simulated": r.is_simulated,
                "timestamp": r.timestamp.isoformat(),
            }
            for r in readings
        ]

        event = self.fusion_engine.fuse(dict(event), reading_dicts)

        # Cross-camera correlation by zone_group and time window
        corr_window = float(config_manager.get("system.cross_camera_window_seconds", 15))
        corr_cutoff = datetime.now(timezone.utc) - timedelta(seconds=corr_window)
        corr_group_id: str | None = None
        related = (
            db.query(EventRecord)
            .join(Camera, EventRecord.camera_id == Camera.id)
            .filter(
                EventRecord.camera_id != camera_id,
                Camera.zone_group == zone_group,
                EventRecord.created_at >= corr_cutoff,
            )
            .order_by(EventRecord.created_at.desc())
            .first()
        )
        if related:
            corr_group_id = related.correlation_group_id or f"corr-{uuid.uuid4().hex[:8]}"
            if not related.correlation_group_id:
                related.correlation_group_id = corr_group_id
                db.add(related)
            expl = dict(event.get("explanation") or {})
            expl["cross_camera"] = {
                "correlation_group_id": corr_group_id,
                "related_event_id": related.id,
                "related_camera_id": related.camera_id,
                "zone_group": zone_group,
            }
            event["explanation"] = expl

        if is_weapon_event:
            existing = (
                db.query(Alert)
                .options(joinedload(Alert.event))
                .filter(
                    Alert.camera_id == camera_id,
                    Alert.cooldown_key == cooldown_key,
                    Alert.status == "open",
                )
                .order_by(Alert.created_at.asc())
                .first()
            )
            if existing is not None:
                ev_rec = existing.event
                label_changed = ev_rec.label != event["label"]
                severity_changed = ev_rec.severity != event["severity"]
                if label_changed or severity_changed:
                    ev_rec.label = event["label"]
                    ev_rec.severity = event["severity"]
                    ev_rec.confidence = float(event.get("confidence", 0.0))
                    ev_rec.track_ids_json = event.get("track_ids") or []
                    ev_rec.explanation_json = event.get("explanation") or {}
                    ev_rec.summary_text = event.get("summary_text", "")
                    ev_rec.is_uncertain = bool(event.get("is_uncertain", False))
                    ev_rec.end_time = datetime.fromtimestamp(now_ts, tz=timezone.utc)
                    existing.severity = ev_rec.severity
                    existing.title = ev_rec.label
                    existing.message = ev_rec.summary_text
                    db.commit()
                    db.refresh(existing)
                if label_changed and self.on_alert_callback:
                    try:
                        self.on_alert_callback({
                            "id": existing.id,
                            "event_id": ev_rec.id,
                            "camera_id": camera_id,
                            "severity": existing.severity,
                            "title": existing.title,
                            "message": existing.message,
                            "status": existing.status,
                            "event_type": ev_rec.event_type,
                            "confidence": ev_rec.confidence,
                            "is_uncertain": ev_rec.is_uncertain,
                            "created_at": existing.created_at.isoformat(),
                        })
                    except Exception:
                        logger.exception("Error invoking alert callback for updated weapon alert")
                return existing
            # No open alert to upsert: enforce normal cooldown before creating a new row
            last = self._last_fired.get(cooldown_key)
            if last is not None and (now_ts - last) < cooldown_s:
                return None
            self._last_fired[cooldown_key] = now_ts

        ev_rec = EventRecord(
            camera_id=camera_id,
            zone_id=event.get("zone_id"),
            event_type=event["event_type"],
            label=event["label"],
            severity=event["severity"],
            confidence=float(event.get("confidence", 0.0)),
            track_ids_json=event.get("track_ids") or [],
            explanation_json=event.get("explanation") or {},
            summary_text=event.get("summary_text", ""),
            is_uncertain=bool(event.get("is_uncertain", False)),
            correlation_group_id=corr_group_id,
            start_time=datetime.fromtimestamp(now_ts, tz=timezone.utc),
        )
        db.add(ev_rec)
        db.commit()
        db.refresh(ev_rec)

        alert = Alert(
            event_id=ev_rec.id,
            camera_id=camera_id,
            severity=ev_rec.severity,
            title=ev_rec.label,
            message=ev_rec.summary_text,
            status="open",
            cooldown_key=cooldown_key,
        )
        db.add(alert)
        db.commit()
        db.refresh(alert)

        source_type = cam.source_type if cam else "unknown"
        # Snapshot policy enforced in backend:
        # - Live webcam / IP (rtsp) cameras: do NOT save any snapshot image file.
        # - Uploaded video files: save event snapshot JPEG as before.
        should_save_snapshot = (source_type == "file") and (frame is not None)
        snapshot_name = self.evidence_manager.save_snapshot(alert.id, frame) if should_save_snapshot else None
        evidence = self.evidence_manager.create_evidence_record(
            db=db,
            alert_id=alert.id,
            event_id=ev_rec.id,
            snapshot_name=snapshot_name,
            metadata={
                "camera_id": camera_id,
                "source_type": source_type,
                "event_type": ev_rec.event_type,
                "explanation": ev_rec.explanation_json,
            },
            sensor_snapshot=reading_dicts,
        )

        if get_buffer_fn is not None:
            self.evidence_manager.schedule_clip_capture(
                evidence_id=evidence.id,
                alert_id=alert.id,
                event_ts=now_ts,
                get_buffer_fn=get_buffer_fn,
                fps=fps,
            )

        if self.on_alert_callback:
            try:
                self.on_alert_callback({
                    "id": alert.id,
                    "event_id": ev_rec.id,
                    "camera_id": camera_id,
                    "severity": alert.severity,
                    "title": alert.title,
                    "message": alert.message,
                    "status": alert.status,
                    "event_type": ev_rec.event_type,
                    "confidence": ev_rec.confidence,
                    "is_uncertain": ev_rec.is_uncertain,
                    "created_at": alert.created_at.isoformat(),
                })
            except Exception:
                logger.exception("Error invoking alert callback")

        # Async second-stage Gemini verification: NEVER blocks local alert or deletes/downgrades it
        if self.gemini_verifier is not None and bool(config_manager.get("models.gemini_verifier.enabled", False)):
            key_frames: list[np.ndarray] = []
            if get_buffer_fn is not None:
                try:
                    raw_buf = get_buffer_fn(now_ts - 4.0)
                    key_frames = [f for _, f in raw_buf]
                except Exception:
                    pass
            if not key_frames and frame is not None:
                key_frames = [frame.copy()]
            self.gemini_verifier.verify_alert_async(
                alert_id=alert.id,
                event_type=ev_rec.event_type,
                event_label=ev_rec.label,
                frames=key_frames,
                cooldown_key=cooldown_key,
                on_complete=self.on_ai_review_callback,
            )

        return alert
