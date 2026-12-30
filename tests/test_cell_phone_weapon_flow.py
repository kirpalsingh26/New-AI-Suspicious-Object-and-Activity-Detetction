from __future__ import annotations

import time
from datetime import datetime, timezone
from types import SimpleNamespace

import numpy as np

from app.db.database import SessionLocal
from app.db.models import Alert, Camera, EventRecord
from app.events.rules.engine import RuleEngine
from app.events.verifier.gemini_verifier import GeminiVerifier
from app.services.reports import build_report_data
from app.vision.types import TrackState


def test_non_person_objects_never_get_standing_or_inactivity():
    phone = TrackState(
        track_id=5,
        class_name="cell phone",
        bbox=(100, 100, 140, 160),
        confidence=0.7,
        foot_point=(120, 160),
        center=(120, 130),
        height_px=60,
        first_seen=0.0,
        last_seen=200.0,
    )
    assert phone.activity == ""

    engine = RuleEngine()
    ev0 = engine.evaluate(1, "cam", 640, 480, [phone], [], [], timestamp=0.0)
    ev1 = engine.evaluate(1, "cam", 640, 480, [phone], [], [], timestamp=200.0)
    assert ev0 == []
    assert ev1 == []


def test_report_shows_only_one_winner_per_holder_object():
    db = SessionLocal()
    cam = Camera(name="QA Single Winner", source_type="file", source_uri="qa.mp4", zone_group="default", enabled=False)
    db.add(cam)
    db.commit()
    db.refresh(cam)
    ev_ids = []
    al_ids = []
    try:
        for lbl, sev, conf in [("Possible Weapon (gun)", "critical", 0.49), ("Possible Weapon (knife)", "high", 0.29)]:
            ev = EventRecord(
                camera_id=cam.id, event_type="weapon_held", label=lbl, severity=sev,
                confidence=conf, track_ids_json=[2], explanation_json={"media_time_s": 5.0},
                summary_text=lbl, is_uncertain=True, start_time=datetime.now(timezone.utc),
            )
            db.add(ev)
            db.commit()
            db.refresh(ev)
            ev_ids.append(ev.id)
            al = Alert(event_id=ev.id, camera_id=cam.id, severity=sev, title=lbl, message=lbl, status="open")
            db.add(al)
            db.commit()
            db.refresh(al)
            al_ids.append(al.id)

        report = build_report_data(db, cam.id, scope="video")
        pw = report["summary"]["possible_weapons_detected"]
        assert len(pw) == 1
        assert "gun" in pw[0].lower()
        assert "49%" in pw[0]
        assert "knife" not in pw[0].lower()
    finally:
        for aid in al_ids:
            row = db.query(Alert).filter(Alert.id == aid).first()
            if row: db.delete(row)
        db.commit()
        for eid in ev_ids:
            row = db.query(EventRecord).filter(EventRecord.id == eid).first()
            if row: db.delete(row)
        db.commit()
        db.delete(cam)
        db.commit()
        db.close()


def test_gemini_candidate_crop_does_not_self_cooldown(monkeypatch):
    called = []
    gv = GeminiVerifier()
    monkeypatch.setattr(
        gv,
        "_cfg",
        lambda: {"enabled": True, "daily_call_limit": 50, "per_event_cooldown_seconds": 30},
    )
    monkeypatch.setattr(
        gv.gateway,
        "quota_snapshot",
        lambda: {"remaining_calls": 10, "minute_calls_remaining": 4},
    )
    monkeypatch.setattr(
        gv,
        "verify_frames",
        lambda **kw: (called.append(kw), {"status": "completed", "verdict": "uncertain"})[1],
    )

    crop = np.full((120, 120, 3), 128, dtype=np.uint8)
    assert gv.verify_weapon_candidate_async("cand:1:2:gun", "possible gun", crop) is True
    # Immediate second call with same key must be cooldown-gated
    assert gv.verify_weapon_candidate_async("cand:1:2:gun", "possible gun", crop) is False
    time.sleep(0.15)
    assert len(called) == 1
    assert called[0]["cooldown_key"] is None
