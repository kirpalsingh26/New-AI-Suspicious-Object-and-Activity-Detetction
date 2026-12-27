from datetime import datetime

from app.events.fusion.engine import SensorFusionEngine
from app.events.rules.engine import RuleEngine
from app.events.rules.geometry import is_schedule_active, point_in_polygon
from app.vision.types import Detection, FaceResult, HandResult, PoseResult, TrackState, WeaponCandidate
from app.vision.weapons.detector import WeaponDetector


def _person(tid=1, bbox=(100, 100, 180, 300), speed=0.0, ts=1000.0, pose=None, hands=None, face=None):
    x1, y1, x2, y2 = bbox
    return TrackState(
        track_id=tid,
        class_name="person",
        bbox=bbox,
        confidence=0.9,
        foot_point=((x1 + x2) / 2, y2),
        center=((x1 + x2) / 2, (y1 + y2) / 2),
        height_px=max(1.0, y2 - y1),
        first_seen=ts,
        last_seen=ts,
        speed_hps=speed,
        pose=pose,
        hands=hands or [],
        face=face,
    )


def test_geometry_and_schedule():
    poly = [[0.2, 0.2], [0.8, 0.2], [0.8, 0.8], [0.2, 0.8]]
    assert point_in_polygon(0.5, 0.5, poly) is True
    assert point_in_polygon(0.1, 0.5, poly) is False
    assert is_schedule_active([], datetime(2026, 12, 27, 12, 0)) is True
    sched = [{"days_of_week": [6], "start_time": "22:00", "end_time": "06:00", "enabled": True}]
    assert is_schedule_active(sched, datetime(2026, 12, 27, 23, 0)) is True  # Sunday overnight
    assert is_schedule_active(sched, datetime(2026, 12, 27, 12, 0)) is False


def test_intrusion_and_loitering_rules():
    engine = RuleEngine()
    zones = [{"id": 1, "name": "Vault", "zone_type": "restricted", "polygon_json": [[0, 0], [1, 0], [1, 1], [0, 1]], "enabled": True, "schedules": []}]
    # Enter at t=0
    e0 = engine.evaluate(1, "Cam1", 640, 480, [_person(1, ts=0.0)], [], zones, 0.0)
    assert not any(e["event_type"] == "intrusion" for e in e0)
    # Dwell 1.5s -> intrusion fires once
    e1 = engine.evaluate(1, "Cam1", 640, 480, [_person(1, ts=1.5)], [], zones, 1.5)
    assert any(e["event_type"] == "intrusion" for e in e1)
    # Same track stays 2s -> does NOT re-fire intrusion
    e2 = engine.evaluate(1, "Cam1", 640, 480, [_person(1, ts=2.5)], [], zones, 2.5)
    assert not any(e["event_type"] == "intrusion" for e in e2)
    # Stay 61s -> loitering fires
    e3 = engine.evaluate(1, "Cam1", 640, 480, [_person(1, ts=61.0)], [], zones, 61.0)
    assert any(e["event_type"] == "loitering" for e in e3)


def test_fall_running_inactivity_covered_face():
    engine = RuleEngine()
    zones = [{"id": 2, "name": "Entry", "zone_type": "restricted", "polygon_json": [[0, 0], [1, 0], [1, 1], [0, 1]], "enabled": True, "schedules": []}]
    pose_flat = PoseResult(track_id=1, keypoints=[], torso_angle_deg=72.0, aspect_ratio=1.4)
    face_cov = FaceResult(track_id=1, visible=True, head_direction="forward", covered=True, status="covered", reason="mask")

    engine.evaluate(1, "Cam1", 640, 480, [_person(1, bbox=(100, 300, 260, 390), speed=2.0, ts=10.0, pose=pose_flat, face=face_cov)], [], zones, 10.0)
    ev = engine.evaluate(1, "Cam1", 640, 480, [_person(1, bbox=(100, 300, 260, 390), speed=2.0, ts=13.5, pose=pose_flat, face=face_cov)], [], zones, 13.5)
    types = {e["event_type"] for e in ev}
    assert "fall" in types
    assert "running" in types
    assert "covered_face" in types

    # Inactivity after 121s still
    e_inact = engine.evaluate(2, "Cam2", 640, 480, [_person(5, ts=100.0)], [], [], 100.0)
    assert not any(e["event_type"] == "inactivity" for e in e_inact)
    e_inact2 = engine.evaluate(2, "Cam2", 640, 480, [_person(5, ts=225.0)], [], [], 225.0)
    assert any(e["event_type"] == "inactivity" for e in e_inact2)


def test_crowd_surge_rule():
    engine = RuleEngine()
    engine.evaluate(1, "Cam1", 640, 480, [_person(1, ts=0.0)], [], [], 0.0)
    crowd = [_person(i, bbox=(50 * i, 100, 50 * i + 40, 250), speed=1.5, ts=2.0) for i in range(1, 7)]
    ev = engine.evaluate(1, "Cam1", 640, 480, crowd, [], [], 2.0)
    assert any(e["event_type"] == "crowd_surge" for e in ev)


def test_weapon_voting_and_severity():
    engine = RuleEngine()
    p = _person(1, ts=1.0)
    wp_firearm = WeaponCandidate(
        bbox=(150, 150, 190, 175),
        class_name="handgun",
        group_type="firearm",
        length_class="short",
        confidence=0.88,
        linked_track_id=1,
        linked_hand="Right",
        source_model="custom",
        consecutive_hits=9,
        window_size=12,
    )
    ev = engine.evaluate(1, "Cam1", 640, 480, [p], [wp_firearm], [], 1.0)
    hits = [e for e in ev if e["event_type"] == "weapon_held"]
    assert len(hits) == 1
    assert hits[0]["severity"] == "critical"

    # Below 5/10 threshold should NOT fire
    wp_low = WeaponCandidate(
        bbox=(150, 150, 190, 175), class_name="knife", group_type="sharp", length_class="short",
        confidence=0.7, linked_track_id=1, linked_hand="Left", consecutive_hits=3, window_size=10,
    )
    ev_low = engine.evaluate(1, "Cam1", 640, 480, [p], [wp_low], [], 2.0)
    assert not any(e["event_type"] == "weapon_held" for e in ev_low)


def test_weapon_detector_proxy_linking():
    import numpy as np
    wd = WeaponDetector()
    # Explicitly test COCO proxy fallback path even when custom ml/models/weapons.pt exists
    wd._model = None
    wd.coco_proxy_enabled = True
    p = _person(1, bbox=(100, 100, 200, 340), hands=[
        HandResult(track_id=1, handedness="Right", landmarks=[(190, 190)], wrist_px=(190, 190), raised=False)
    ])
    dets = [Detection(bbox=(185, 180, 220, 225), confidence=0.75, class_id=43, class_name="knife")]
    frame = np.zeros((480, 640, 3), dtype=np.uint8)
    res = None
    for _ in range(8):
        res = wd.detect(frame, dets, [p])
    assert res and res[0].linked_track_id == 1
    assert res[0].consecutive_hits == 8
    assert res[0].group_type == "sharp"
    assert res[0].source_model == "coco_proxy"


def test_punch_fight_robbery_abandoned_object():
    engine = RuleEngine()
    # Punch/slap: fast wrist moving toward person 2
    p1_t0 = _person(1, bbox=(100, 100, 180, 300), hands=[HandResult(1, "Right", [], (160, 180), raised=True)])
    p2_t0 = _person(2, bbox=(200, 100, 280, 300), hands=[HandResult(2, "Left", [], (210, 150), raised=True)])
    engine.evaluate(1, "Cam1", 640, 480, [p1_t0, p2_t0], [], [], 0.0)
    p1_t1 = _person(1, bbox=(100, 100, 180, 300), speed=1.8, hands=[HandResult(1, "Right", [], (250, 180), raised=True)])
    p2_t1 = _person(2, bbox=(200, 100, 280, 300), speed=1.5, hands=[HandResult(2, "Left", [], (210, 150), raised=True)])
    wp = WeaponCandidate(bbox=(170, 170, 210, 190), class_name="handgun", group_type="firearm", length_class="short", confidence=0.8, linked_track_id=1, linked_hand="Right", consecutive_hits=3, window_size=12)
    ev1 = engine.evaluate(1, "Cam1", 640, 480, [p1_t1, p2_t1], [wp], [], 0.1)
    assert any(e["event_type"] == "possible_punch_slap" for e in ev1)
    assert any(e["event_type"] == "possible_robbery" for e in ev1)

    # Fight: 2 windows of close high motion
    engine.evaluate(1, "Cam1", 640, 480, [p1_t1, p2_t1], [], [], 1.2)
    ev_f = engine.evaluate(1, "Cam1", 640, 480, [p1_t1, p2_t1], [], [], 2.5)
    assert any(e["event_type"] == "possible_fight" for e in ev_f)

    # Abandoned bag: stationary 31s with owner away
    bag = TrackState(track_id=9, class_name="backpack", bbox=(400, 350, 450, 410), confidence=0.85, foot_point=(425, 410), center=(425, 380), height_px=60, first_seen=0.0, last_seen=0.0)
    engine.evaluate(3, "Cam3", 640, 480, [bag], [], [], 0.0)
    ev_ab = engine.evaluate(3, "Cam3", 640, 480, [bag], [], [], 32.0)
    assert any(e["event_type"] == "abandoned_object" for e in ev_ab)


def test_sensor_fusion_boosts_confidence_and_labels_simulated():
    fusion = SensorFusionEngine()
    ev = {"event_type": "intrusion", "confidence": 0.65, "explanation": {}, "summary_text": "Intrusion."}
    readings = [{"motion_detected": True, "distance_cm": 90.0, "is_simulated": True}]
    fused = fusion.fuse(ev, readings)
    assert fused["confidence"] > 0.65
    assert "SIMULATED SENSOR" in fused["summary_text"]
    assert fused["explanation"]["sensor_fusion"]["contains_simulated_sensor"] is True
