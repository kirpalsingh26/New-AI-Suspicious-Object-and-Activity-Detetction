from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path

import cv2
import numpy as np
from fastapi.testclient import TestClient

from app.core.config import PROJECT_ROOT, env_settings
from app.db.database import SessionLocal
from app.db.models import Alert, EventRecord, Evidence, TrackRecord
from app.main import app
from app.services.pipeline import pipeline_manager


def test_reports_with_and_without_events_and_pdf_export():
    samples_dir = PROJECT_ROOT / "docs" / "report_samples"
    samples_dir.mkdir(parents=True, exist_ok=True)
    snap_name = "test_report_snap.jpg"
    snap_path = pipeline_manager.evidence.evidence_dir() / snap_name
    snap_img = np.full((240, 320, 3), 235, dtype=np.uint8)
    cv2.rectangle(snap_img, (40, 40), (140, 200), (48, 79, 169), 3)
    cv2.putText(snap_img, "Person #7", (42, 34), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (48, 79, 169), 2)
    cv2.imwrite(str(snap_path), snap_img)

    try:
        with TestClient(app) as client:
            tok = client.post(
                "/api/auth/login",
                json={"username": env_settings.admin_username, "password": env_settings.admin_password},
            ).json()["access_token"]
            headers = {"Authorization": f"Bearer {tok}"}

            # 1. Camera with NO events
            c_empty = client.post(
                "/api/cameras",
                json={"name": "Empty Hallway Clip.mp4", "source_type": "file", "source_uri": "data/samples/missing.mp4", "enabled": False},
                headers=headers,
            ).json()
            cid_empty = c_empty["id"]

            j_empty = client.get(f"/api/cameras/{cid_empty}/report?scope=video&format=json", headers=headers)
            assert j_empty.status_code == 200
            d_empty = j_empty.json()
            assert d_empty["summary"]["total_events"] == 0
            assert "not guaranteed unique people" in d_empty["summary"]["tracked_ids_note"].lower()
            assert any("human review" in x.lower() for x in d_empty["limitations"])

            c_empty_csv = client.get(f"/api/cameras/{cid_empty}/report?scope=video&format=csv", headers=headers)
            assert c_empty_csv.status_code == 200
            assert "No events recorded" in c_empty_csv.text

            pdf_empty = client.get(f"/api/cameras/{cid_empty}/report?scope=video&format=pdf", headers=headers)
            assert pdf_empty.status_code == 200
            assert pdf_empty.content.startswith(b"%PDF")
            (samples_dir / "report_no_events.pdf").write_bytes(pdf_empty.content)

            # 2. Camera WITH events, snapshot, track IDs, and separate Gemini review
            c_ev = client.post(
                "/api/cameras",
                json={"name": "Entrance Demo Clip.mp4", "source_type": "file", "source_uri": "data/samples/missing.mp4", "enabled": False},
                headers=headers,
            ).json()
            cid_ev = c_ev["id"]

            db = SessionLocal()
            try:
                now = datetime.now(timezone.utc)
                db.add(TrackRecord(camera_id=cid_ev, track_id=7, class_name="person", first_seen=now, last_seen=now, max_speed=1.4, last_activity="walking"))
                db.add(TrackRecord(camera_id=cid_ev, track_id=12, class_name="backpack", first_seen=now, last_seen=now, max_speed=0.0, last_activity="standing"))

                ev1 = EventRecord(
                    camera_id=cid_ev,
                    event_type="intrusion",
                    label="Zone Intrusion",
                    severity="high",
                    confidence=0.89,
                    track_ids_json=[7],
                    explanation_json={"rule": "intrusion", "media_time_s": 4.2, "reason": "Entered restricted area for 1.6s."},
                    summary_text="Person #7 entered restricted zone 'Entry' for 1.6s.",
                    start_time=now,
                )
                ev2 = EventRecord(
                    camera_id=cid_ev,
                    event_type="weapon_held",
                    label="Possible Weapon (knife)",
                    severity="critical",
                    confidence=0.72,
                    track_ids_json=[7],
                    explanation_json={"rule": "weapon_held", "model": "coco_proxy", "media_time_s": 11.5, "reason": "Detected knife proxy linked to hand."},
                    summary_text="Possible knife linked to person #7 hand in 8/12 frames.",
                    is_uncertain=True,
                    start_time=now,
                )
                db.add_all([ev1, ev2])
                db.commit()
                db.refresh(ev1)
                db.refresh(ev2)

                al1 = Alert(
                    event_id=ev1.id,
                    camera_id=cid_ev,
                    severity="high",
                    title="Zone Intrusion",
                    message=ev1.summary_text,
                    status="verified",
                    ai_verdict="confirmed",
                    ai_disagreement=False,
                    ai_review_json={"status": "completed", "verdict": "confirmed", "reason": "Visible person inside marked boundary."},
                )
                al2 = Alert(
                    event_id=ev2.id,
                    camera_id=cid_ev,
                    severity="critical",
                    title="Possible Weapon (knife)",
                    message=ev2.summary_text,
                    status="false_alarm",
                    ai_verdict="rejected",
                    ai_disagreement=True,
                    ai_review_json={"status": "completed", "verdict": "rejected", "reason": "Object appears to be a ruler/pen, not a knife."},
                )
                db.add_all([al1, al2])
                db.commit()
                db.refresh(al1)
                db.refresh(al2)

                db.add(Evidence(alert_id=al1.id, event_id=ev1.id, snapshot_path=snap_name, clip_status="ready"))
                db.add(Evidence(alert_id=al2.id, event_id=ev2.id, snapshot_path=snap_name, clip_status="unavailable"))
                db.commit()
            finally:
                db.close()

            j_ev = client.get(f"/api/cameras/{cid_ev}/report?scope=video&format=json", headers=headers)
            assert j_ev.status_code == 200
            d_ev = j_ev.json()
            assert d_ev["summary"]["total_events"] == 2
            assert d_ev["summary"]["critical_alerts"] == 1
            assert d_ev["summary"]["unique_tracked_ids"] == 2
            assert "snapshot_path" not in d_ev["events"][0]
            assert "person" in d_ev["summary"]["objects_detected"]
            assert any("knife" in w.lower() for w in d_ev["summary"]["possible_weapons_detected"])
            assert d_ev["events"][0]["gemini_review"]["verdict"] == "confirmed"
            assert d_ev["events"][1]["gemini_review"]["disagreement"] is True
            assert d_ev["events"][1]["operator_status"] == "false_alarm"

            pdf_ev = client.get(f"/api/cameras/{cid_ev}/report?scope=video&format=pdf", headers=headers)
            assert pdf_ev.status_code == 200
            assert pdf_ev.content.startswith(b"%PDF")
            assert b"/Subtype /Image" not in pdf_ev.content
            (samples_dir / "report_with_events.pdf").write_bytes(pdf_ev.content)

            csv_ev = client.get(f"/api/cameras/{cid_ev}/report?scope=video&format=csv", headers=headers)
            assert csv_ev.status_code == 200
            assert "Zone Intrusion" in csv_ev.text
            assert "rejected" in csv_ev.text

            # Cleanup test cameras
            client.delete(f"/api/cameras/{cid_empty}", headers=headers)
            client.delete(f"/api/cameras/{cid_ev}", headers=headers)
    finally:
        snap_path.unlink(missing_ok=True)
