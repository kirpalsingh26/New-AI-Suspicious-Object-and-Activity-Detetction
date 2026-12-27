from __future__ import annotations

from types import SimpleNamespace

from app.events.weapon_grouping import (
    REVIEW_LABEL,
    WeaponEpisodeTracker,
    group_weapon_detections,
)
from app.services.reports import render_report_csv, render_report_pdf


def test_gun_only_with_stray_knife_and_long_gun_shows_only_gun():
    items = []
    for i in range(60):
        t = round(0.5 + i * 0.1, 2)
        if i in (12, 33):
            continue
        dx = i * 0.7
        bbox = [100 + dx, 120, 180 + dx, 190]
        if i in (15, 40):
            cls, conf = "knife", 0.62
        elif i % 4 == 0:
            cls, conf = "long_gun", 0.55
        else:
            cls, conf = "handgun", (0.72 if i == 25 else 0.58)
        holder = None if i % 5 == 0 else 2
        items.append({
            "class_name": cls,
            "confidence": conf,
            "bbox": bbox,
            "holder_id": holder,
            "hand": "Right",
            "timestamp": 1000.0 + t,
            "media_time_s": t,
            "frame_index": i,
            "object_id": i // 3 + 1,
        })

    grouped = group_weapon_detections(items)
    assert len(grouped) == 1
    w = grouped[0]
    assert w["type"] == "Gun"
    assert w["holder_id"] == 2
    assert w["best_confidence"] == 0.72
    assert w["severity"] == "critical"
    assert w["review_required"] is False
    assert "knife" not in w["display_text"].lower()


def test_knife_only_with_stray_gun_shows_only_knife():
    items = []
    for i in range(30):
        t = round(i * 0.1, 2)
        cls, conf = ("handgun", 0.52) if i in (7, 19) else ("knife", 0.68)
        items.append({
            "class_name": cls,
            "confidence": conf,
            "bbox": [300, 150, 360, 240],
            "holder_id": 4,
            "hand": "Right",
            "timestamp": 1000.0 + t,
            "media_time_s": t,
            "frame_index": i,
        })

    grouped = group_weapon_detections(items)
    assert len(grouped) == 1
    assert grouped[0]["type"] == "Knife"
    assert grouped[0]["severity"] == "high"
    assert grouped[0]["holder_id"] == 4
    assert "gun" not in grouped[0]["display_text"].lower()


def test_both_weapons_together_different_hands_10_plus_frames_stay_two():
    items = []
    for i in range(12):
        t = round(i * 0.1, 2)
        items.append({
            "class_name": "handgun",
            "confidence": 0.78,
            "bbox": [60, 120, 130, 190],
            "holder_id": 1,
            "hand": "Left",
            "timestamp": 1000.0 + t,
            "media_time_s": t,
            "frame_index": i,
        })
        items.append({
            "class_name": "knife",
            "confidence": 0.72,
            "bbox": [420, 140, 490, 250],
            "holder_id": 1,
            "hand": "Right",
            "timestamp": 1000.0 + t,
            "media_time_s": t,
            "frame_index": i,
        })

    grouped = group_weapon_detections(items, dual_weapon_min_frames=10)
    assert len(grouped) == 2
    assert sorted(w["type"] for w in grouped) == ["Gun", "Knife"]


def test_both_weapons_same_person_under_10_frames_collapses_to_one():
    items = []
    for i in range(6):
        t = round(i * 0.1, 2)
        items.append({
            "class_name": "handgun",
            "confidence": 0.80,
            "bbox": [60, 120, 130, 190],
            "holder_id": 1,
            "hand": "Left",
            "timestamp": 1000.0 + t,
            "media_time_s": t,
            "frame_index": i,
        })
        items.append({
            "class_name": "knife",
            "confidence": 0.55,
            "bbox": [420, 140, 490, 250],
            "holder_id": 1,
            "hand": "Right",
            "timestamp": 1000.0 + t,
            "media_time_s": t,
            "frame_index": i,
        })

    grouped = group_weapon_detections(items, dual_weapon_min_frames=10)
    assert len(grouped) == 1
    assert grouped[0]["type"] == "Gun"


def test_close_vote_shows_weapon_needs_review():
    items = [
        {"class_name": "handgun", "confidence": 0.60, "bbox": [100, 100, 160, 160], "holder_id": 3, "media_time_s": 1.0, "timestamp": 1001.0, "frame_index": 1},
        {"class_name": "knife", "confidence": 0.58, "bbox": [102, 101, 162, 161], "holder_id": 3, "media_time_s": 1.1, "timestamp": 1001.1, "frame_index": 2},
        {"class_name": "handgun", "confidence": 0.59, "bbox": [103, 101, 163, 161], "holder_id": 3, "media_time_s": 1.2, "timestamp": 1001.2, "frame_index": 3},
        {"class_name": "knife", "confidence": 0.57, "bbox": [104, 102, 164, 162], "holder_id": 3, "media_time_s": 1.3, "timestamp": 1001.3, "frame_index": 4},
    ]
    grouped = group_weapon_detections(items)
    assert len(grouped) == 1
    assert grouped[0]["type"] == REVIEW_LABEL
    assert grouped[0]["review_required"] is True
    assert grouped[0]["severity"] == "critical"


def test_track_id_change_and_unlinked_overlap_merge_to_same_person():
    items = [
        {"class_name": "handgun", "confidence": 0.65, "bbox": [200, 100, 260, 150], "holder_id": 2, "media_time_s": 1.0, "timestamp": 1001.0, "frame_index": 1},
        {"class_name": "handgun", "confidence": 0.62, "bbox": [202, 101, 262, 151], "holder_id": None, "media_time_s": 1.2, "timestamp": 1001.2, "frame_index": 2},
        # Track ID switches from #2 -> #7 on the exact same overlapping weapon box
        {"class_name": "handgun", "confidence": 0.68, "bbox": [204, 102, 264, 152], "holder_id": 7, "media_time_s": 1.4, "timestamp": 1001.4, "frame_index": 3},
        {"class_name": "handgun", "confidence": 0.70, "bbox": [205, 102, 265, 152], "holder_id": 2, "media_time_s": 1.6, "timestamp": 1001.6, "frame_index": 4},
    ]
    grouped = group_weapon_detections(items)
    assert len(grouped) == 1
    assert grouped[0]["type"] == "Gun"
    assert grouped[0]["holder_id"] == 2  # most frequent holder ID


def test_live_mode_uses_last_3_seconds_with_hysteresis():
    tracker = WeaponEpisodeTracker(live_mode=True, live_window_s=3.0)
    # 0.0–1.5s: Gun clearly dominates
    for i in range(6):
        wp = SimpleNamespace(
            bbox=(100, 100, 160, 160),
            linked_track_id=1,
            linked_hand="Right",
            object_id=1,
            object_key="k1",
            class_name="handgun",
            confidence=0.70,
        )
        res = tracker.update([wp], timestamp=100.0 + i * 0.2, frame_index=i)
        assert res[id(wp)]["type"] == "Gun"

    # One stray knife frame at t=1.4s must NOT flip label away from Gun
    wp_stray = SimpleNamespace(
        bbox=(102, 101, 162, 161),
        linked_track_id=1,
        linked_hand="Right",
        object_id=1,
        object_key="k1",
        class_name="knife",
        confidence=0.75,
    )
    res_stray = tracker.update([wp_stray], timestamp=101.4, frame_index=7)
    assert res_stray[id(wp_stray)]["type"] == "Gun"

    # After 3s window expires (> 104.5s), fresh Knife frames dominate -> flips cleanly to Knife
    for i in range(5):
        wp_k = SimpleNamespace(
            bbox=(100, 100, 160, 160),
            linked_track_id=1,
            linked_hand="Right",
            object_id=1,
            object_key="k1",
            class_name="knife",
            confidence=0.72,
        )
        res_k = tracker.update([wp_k], timestamp=105.0 + i * 0.2, frame_index=20 + i)
    assert res_k[id(wp_k)]["type"] == "Knife"


def test_csv_and_pdf_exports_show_only_winning_label():
    grouped = group_weapon_detections([
        {"class_name": "handgun", "confidence": 0.70, "bbox": [100, 100, 180, 180], "holder_id": 2, "media_time_s": 7.0, "timestamp": 1007.0, "frame_index": 1},
        {"class_name": "knife", "confidence": 0.55, "bbox": [102, 101, 182, 181], "holder_id": 2, "media_time_s": 7.1, "timestamp": 1007.1, "frame_index": 2},
        {"class_name": "handgun", "confidence": 0.68, "bbox": [104, 102, 184, 182], "holder_id": None, "media_time_s": 7.2, "timestamp": 1007.2, "frame_index": 3},
    ])
    report = {
        "header": {
            "report_id": "RPT-TEST",
            "camera_name": "Test Video",
            "source_type": "file",
            "detector_mode": "cctv",
            "scope": "video",
            "date": "2026-12-28",
            "time_range": "00:00.0 – 00:15.0",
            "duration_label": "00:15.0",
        },
        "summary": {
            "total_events": 0,
            "critical_alerts": 0,
            "unique_tracked_ids": 1,
            "tracked_ids_note": "not guaranteed unique",
            "peak_people_count": 1,
            "events_by_type": {},
            "events_by_severity": {},
            "objects_detected": ["person"],
            "possible_weapons": grouped,
            "possible_weapons_detected": [w["display_text"] for w in grouped],
        },
        "events": [],
        "system_info": {"fps": 10.0, "models": [], "unavailable_or_proxy_features": []},
        "limitations": ["Review required."],
    }
    csv_text = render_report_csv(report)
    assert "Gun,holder #2" in csv_text
    assert "knife" not in csv_text.lower()

    pdf_bytes = render_report_pdf(report)
    assert pdf_bytes.startswith(b"%PDF")
