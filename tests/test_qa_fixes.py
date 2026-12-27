from __future__ import annotations

import threading
from types import SimpleNamespace

from fastapi.testclient import TestClient

from app.api.routes_cameras import camera_mjpeg_stream
from app.core.config import env_settings
from app.events.alerts.manager import AlertManager
from app.events.evidence.manager import EvidenceManager
from app.events.fusion.engine import SensorFusionEngine
from app.db.database import SessionLocal
from app.db.models import Alert, Camera, EventRecord, Sensor
from app.main import app
from app.services.pipeline import pipeline_manager
from app.vision.sources.capture import VideoSourceWorker


def test_mjpeg_stream_exits_when_pipeline_stopped():
    import asyncio

    stop_evt = threading.Event()
    stop_evt.set()
    fake_pipe = SimpleNamespace(_stop=stop_evt, render_frame_jpeg=lambda *a, **k: b"jpg")
    old = pipeline_manager.pipelines.get(9999)
    pipeline_manager.pipelines[9999] = fake_pipe
    try:
        resp = camera_mjpeg_stream(9999, _=None)

        async def _collect():
            return [chunk async for chunk in resp.body_iterator]

        assert asyncio.run(_collect()) == []
    finally:
        if old is None:
            pipeline_manager.pipelines.pop(9999, None)
        else:
            pipeline_manager.pipelines[9999] = old


def test_register_sensor_marks_test_device_as_simulated():
    import uuid

    dev_id = f"test-qa-{uuid.uuid4().hex[:8]}"
    with TestClient(app) as client:
        login = client.post(
            "/api/auth/login",
            json={"username": env_settings.admin_username, "password": env_settings.admin_password},
        )
        assert login.status_code == 200
        headers = {"Authorization": f"Bearer {login.json()['access_token']}"}
        res = client.post(
            "/api/sensors",
            headers=headers,
            json={"device_id": dev_id, "name": "QA Test Sensor", "zone_name": "default", "is_simulated": False},
        )
        assert res.status_code == 201, res.text
        assert res.json()["is_simulated"] is True
        # Clean up test record only
        db = SessionLocal()
        try:
            row = db.query(Sensor).filter(Sensor.device_id == dev_id).first()
            if row:
                db.delete(row)
                db.commit()
        finally:
            db.close()


def test_webcam_error_message_is_actionable(monkeypatch):
    class _ClosedCap:
        def isOpened(self):
            return False

        def release(self):
            pass

    monkeypatch.setattr("app.vision.sources.capture.cv2.VideoCapture", lambda *a, **k: _ClosedCap())
    worker = VideoSourceWorker(camera_id=1, source_type="webcam", source_uri="0")
    assert worker._open_capture() is None
    assert "Webcam index 0" in worker.last_error
    assert "permission" in worker.last_error.lower()


def test_weapon_upsert_does_not_overwrite_reviewed_closed_alert():
    import uuid
    from datetime import datetime, timezone

    db = SessionLocal()
    ck = f"weapon:qa:{uuid.uuid4().hex[:8]}"
    created_cam = None
    created_alerts = []
    created_events = []
    try:
        cam = Camera(name="QA Weapon Cam", source_type="file", source_uri="qa.mp4", zone_group="default", enabled=False)
        db.add(cam)
        db.commit()
        db.refresh(cam)
        created_cam = cam

        ev_old = EventRecord(
            camera_id=cam.id, event_type="weapon_held", label="Possible Weapon (knife)",
            severity="high", confidence=0.6, track_ids_json=[1], explanation_json={},
            summary_text="old", is_uncertain=True, start_time=datetime.now(timezone.utc),
        )
        db.add(ev_old)
        db.commit()
        db.refresh(ev_old)
        created_events.append(ev_old.id)

        a_old = Alert(
            event_id=ev_old.id, camera_id=cam.id, severity="high",
            title="Possible Weapon (knife)", message="old", status="false_alarm", cooldown_key=ck,
        )
        db.add(a_old)
        db.commit()
        db.refresh(a_old)
        created_alerts.append(a_old.id)

        mgr = AlertManager(EvidenceManager(), SensorFusionEngine())
        new_alert = mgr.process_event(
            db,
            {
                "camera_id": cam.id,
                "event_type": "weapon_held",
                "label": "Possible Weapon (gun)",
                "severity": "critical",
                "confidence": 0.9,
                "track_ids": [1],
                "is_uncertain": True,
                "explanation": {"rule": "weapon_held"},
                "summary_text": "new",
                "cooldown_key": ck,
                "timestamp": 1000.0,
            },
        )
        assert new_alert is not None and new_alert.id != a_old.id
        created_alerts.append(new_alert.id)
        created_events.append(new_alert.event_id)

        db.refresh(a_old)
        assert a_old.status == "false_alarm"
        assert a_old.title == "Possible Weapon (knife)"
    finally:
        for aid in created_alerts:
            row = db.query(Alert).filter(Alert.id == aid).first()
            if row:
                db.delete(row)
        db.commit()
        for eid in created_events:
            row = db.query(EventRecord).filter(EventRecord.id == eid).first()
            if row:
                db.delete(row)
        db.commit()
        if created_cam is not None:
            db.delete(created_cam)
            db.commit()
        db.close()
