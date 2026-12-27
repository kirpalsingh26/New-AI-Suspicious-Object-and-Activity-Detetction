from __future__ import annotations

import time

import numpy as np
from fastapi.testclient import TestClient

from app.core.config import env_settings
from app.db.database import SessionLocal
from app.db.models import Alert, Evidence
from app.events.alerts.manager import AlertManager
from app.events.evidence.manager import EvidenceManager
from app.events.fusion.engine import SensorFusionEngine
from app.main import app


def test_snapshot_policy_live_vs_uploaded_video():
    ev_mgr = EvidenceManager()
    ev_dir = ev_mgr.evidence_dir()
    before_files = set(p.name for p in ev_dir.glob("*.jpg"))
    alert_mgr = AlertManager(evidence_manager=ev_mgr, fusion_engine=SensorFusionEngine())
    frame = np.full((240, 320, 3), 180, dtype=np.uint8)
    created_jpgs = []

    try:
        with TestClient(app) as client:
            tok = client.post(
                "/api/auth/login",
                json={"username": env_settings.admin_username, "password": env_settings.admin_password},
            ).json()["access_token"]
            headers = {"Authorization": f"Bearer {tok}"}

            # 1. Live webcam camera
            c_live = client.post(
                "/api/cameras",
                json={"name": "Policy Live Webcam", "source_type": "webcam", "source_uri": "0", "enabled": False},
                headers=headers,
            ).json()
            # 2. Uploaded video camera
            c_file = client.post(
                "/api/cameras",
                json={"name": "Policy Uploaded Video", "source_type": "file", "source_uri": "data/samples/missing.mp4", "enabled": False},
                headers=headers,
            ).json()

            db = SessionLocal()
            try:
                now = time.time()
                al_live = alert_mgr.process_event(
                    db=db,
                    event={
                        "camera_id": c_live["id"],
                        "event_type": "intrusion",
                        "label": "Zone Intrusion (Live)",
                        "severity": "high",
                        "confidence": 0.9,
                        "track_ids": [1],
                        "explanation": {"rule": "intrusion", "reason": "Test live event"},
                        "summary_text": "Live test intrusion.",
                        "cooldown_key": f"policy-live-{now}",
                        "timestamp": now,
                    },
                    frame=frame,
                )
                assert al_live is not None
                ev_live = db.query(Evidence).filter(Evidence.alert_id == al_live.id).first()
                assert ev_live is not None
                assert ev_live.snapshot_path is None
                after_live_files = set(p.name for p in ev_dir.glob("*.jpg"))
                assert f"alert_{al_live.id}.jpg" not in (after_live_files - before_files)

                al_file = alert_mgr.process_event(
                    db=db,
                    event={
                        "camera_id": c_file["id"],
                        "event_type": "intrusion",
                        "label": "Zone Intrusion (File)",
                        "severity": "high",
                        "confidence": 0.9,
                        "track_ids": [2],
                        "explanation": {"rule": "intrusion", "reason": "Test uploaded video event"},
                        "summary_text": "File test intrusion.",
                        "cooldown_key": f"policy-file-{now}",
                        "timestamp": now,
                    },
                    frame=frame,
                )
                assert al_file is not None
                ev_file = db.query(Evidence).filter(Evidence.alert_id == al_file.id).first()
                assert ev_file is not None
                assert ev_file.snapshot_path == f"alert_{al_file.id}.jpg"
                saved_path = ev_dir / ev_file.snapshot_path
                assert saved_path.exists()
                created_jpgs.append(saved_path)

                # Confirm API returns camera_source_type for UI copy
                api_live = client.get(f"/api/incidents/{al_live.id}", headers=headers).json()
                api_file = client.get(f"/api/incidents/{al_file.id}", headers=headers).json()
                assert api_live["camera_source_type"] == "webcam"
                assert api_file["camera_source_type"] == "file"

                # Confirm evidence folder did not gain any live-camera snapshot
                after_files = set(p.name for p in ev_dir.glob("*.jpg"))
                new_files = after_files - before_files
                assert f"alert_{al_file.id}.jpg" in after_files
                assert new_files.issubset({f"alert_{al_file.id}.jpg"})
            finally:
                db.close()

            client.delete(f"/api/cameras/{c_live['id']}", headers=headers)
            client.delete(f"/api/cameras/{c_file['id']}", headers=headers)
    finally:
        for p in created_jpgs:
            p.unlink(missing_ok=True)
