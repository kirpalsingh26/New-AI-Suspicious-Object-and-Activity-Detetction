from __future__ import annotations

from datetime import datetime, timezone
from types import SimpleNamespace

from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker
from sqlalchemy.pool import StaticPool

from app.db.database import Base
from app.db.models import Alert, Camera, EventRecord
from app.events.alerts.manager import AlertManager
from app.events.fusion.engine import SensorFusionEngine
from app.services.reports import build_report_data, render_report_csv


class _EvidenceManager:
    def __init__(self) -> None:
        self.created = 0

    def create_evidence_record(self, **_kwargs):
        self.created += 1
        return SimpleNamespace(id=self.created)

    def save_snapshot(self, *_args, **_kwargs):
        raise AssertionError("webcam alert should not save a snapshot")


def test_weapon_alert_and_report_row_update_when_vote_changes_label():
    engine = create_engine(
        "sqlite://",
        connect_args={"check_same_thread": False},
        poolclass=StaticPool,
    )
    Base.metadata.create_all(engine)
    db = sessionmaker(bind=engine)()
    camera = Camera(
        name="weapon-upsert-test",
        source_type="webcam",
        source_uri="0",
        location="test",
        zone_group="test",
        detector_mode="cctv",
        enabled=False,
        status="offline",
    )
    db.add(camera)
    db.commit()
    db.refresh(camera)

    evidence = _EvidenceManager()
    manager = AlertManager(evidence, SensorFusionEngine())
    base_ts = datetime.now(timezone.utc).timestamp()

    def event(label: str, timestamp: float, object_id: int = 41) -> dict:
        return {
            "camera_id": camera.id,
            "event_type": "weapon_held",
            "label": label,
            "severity": "high",
            "confidence": 0.8,
            "track_ids": [],
            "is_uncertain": True,
            "explanation": {
                "rule": "weapon_held",
                "weapon_object_id": object_id,
                "weapon_object_key": f"session:{camera.id}:{object_id}",
            },
            "summary_text": f"Review {label}",
            "cooldown_key": f"weapon:{camera.id}:session:{camera.id}:{object_id}",
            "timestamp": timestamp,
        }

    first = manager.process_event(db, event("Possible Weapon (unidentified weapon)", base_ts))
    updated = manager.process_event(db, event("Possible Weapon (handgun)", base_ts + 1))
    separate = manager.process_event(db, event("Possible Weapon (knife)", base_ts + 2, object_id=42))

    assert first is not None
    assert updated is not None
    assert updated.id == first.id
    assert updated.title == "Possible Weapon (handgun)"
    assert separate is not None
    assert separate.id != first.id
    assert db.query(Alert).count() == 2
    assert db.query(EventRecord).count() == 2
    assert evidence.created == 2

    report = build_report_data(db, camera.id, scope="video")
    assert len(report["events"]) == 2
    assert len(report["summary"]["possible_weapons_detected"]) == 2
    by_object = {item["weapon_object_id"]: item for item in report["events"]}
    assert by_object[41]["label"] == "Possible Weapon (handgun)"
    assert by_object[42]["label"] == "Possible Weapon (knife)"
    assert by_object[41]["weapon_object_key"] == f"session:{camera.id}:41"
    assert f"session:{camera.id}:41" in render_report_csv(report)

    db.close()
    Base.metadata.drop_all(engine)
    engine.dispose()
