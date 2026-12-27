from __future__ import annotations

from app.events.weapon_grouping import UNIDENTIFIED_LABEL, group_weapon_detections
from app.services.reports import render_report_csv, render_report_pdf


def test_hundreds_of_repeated_handgun_detections_plus_stray_knife_collapse_to_one():
    items = []
    # Simulate 80 frames of the same physical handgun moving slightly across frames
    # with changing object_ids, brief drops, unlinked frames, and 3 stray 'knife' mislabels.
    for i in range(80):
        t = round(1.0 + i * 0.1, 2)
        if i in (20, 21, 55):
            continue  # brief detection drops
        dx = i * 0.8
        is_crop = i % 3 == 0
        bbox = [100 + dx, 120, 180 + dx, 190] if not is_crop else [105 + dx, 125, 172 + dx, 185]
        cls = "knife" if i in (15, 38, 61) else "handgun"
        conf = 0.66 if cls == "knife" else (0.72 if i == 42 else 0.55)
        holder = None if i % 5 == 0 else 2
        items.append({
            "class_name": cls,
            "confidence": conf,
            "bbox": bbox,
            "holder_id": holder,
            "timestamp": 1000.0 + t,
            "media_time_s": t,
            "frame_index": i,
            "object_id": i // 4 + 1,  # constantly changing object IDs!
        })

    grouped = group_weapon_detections(items, max_gap_s=5.0)
    assert len(grouped) == 1
    w = grouped[0]
    assert w["type"] == "handgun"
    assert w["review_required"] is False
    assert w["holder_id"] == 2
    assert w["holder_label"] == "holder #2"
    assert w["first_seen_s"] == 1.0
    assert w["last_seen_s"] == 8.9
    assert w["best_confidence"] == 0.72
    assert w["severity"] == "critical"
    assert "knife" not in w["display_text"]
    assert w["detections_count"] == 77


def test_unlinked_and_holder_merge_and_keep_known_holder():
    items = [
        {"class_name": "handgun", "confidence": 0.59, "bbox": [200, 100, 260, 150], "holder_id": None, "media_time_s": 2.0, "timestamp": 1002.0, "frame_index": 60},
        {"class_name": "handgun", "confidence": 0.64, "bbox": [204, 102, 264, 152], "holder_id": 2, "media_time_s": 2.1, "timestamp": 1002.1, "frame_index": 63},
        {"class_name": "handgun", "confidence": 0.57, "bbox": [208, 104, 268, 154], "holder_id": None, "media_time_s": 2.2, "timestamp": 1002.2, "frame_index": 66},
    ]
    grouped = group_weapon_detections(items)
    assert len(grouped) == 1
    assert grouped[0]["holder_id"] == 2
    assert grouped[0]["holder_label"] == "holder #2"


def test_close_vote_becomes_unidentified_weapon_review():
    items = [
        {"class_name": "handgun", "confidence": 0.60, "bbox": [100, 100, 160, 160], "holder_id": 3, "media_time_s": 1.0, "timestamp": 1001.0, "frame_index": 1},
        {"class_name": "knife", "confidence": 0.58, "bbox": [102, 101, 162, 161], "holder_id": 3, "media_time_s": 1.1, "timestamp": 1001.1, "frame_index": 2},
        {"class_name": "handgun", "confidence": 0.59, "bbox": [103, 101, 163, 161], "holder_id": 3, "media_time_s": 1.2, "timestamp": 1001.2, "frame_index": 3},
        {"class_name": "knife", "confidence": 0.57, "bbox": [104, 102, 164, 162], "holder_id": 3, "media_time_s": 1.3, "timestamp": 1001.3, "frame_index": 4},
    ]
    grouped = group_weapon_detections(items)
    assert len(grouped) == 1
    assert grouped[0]["type"] == UNIDENTIFIED_LABEL
    assert grouped[0]["review_required"] is True
    assert grouped[0]["severity"] == "critical"  # firearm is in close top-2


def test_two_real_weapons_visible_simultaneously_stay_separate():
    items = [
        # Frame 1: left handgun + right knife
        {"class_name": "handgun", "confidence": 0.81, "bbox": [50, 100, 120, 170], "holder_id": 1, "media_time_s": 5.0, "timestamp": 1005.0, "frame_index": 10},
        {"class_name": "knife", "confidence": 0.74, "bbox": [520, 200, 600, 290], "holder_id": 2, "media_time_s": 5.0, "timestamp": 1005.0, "frame_index": 10},
        # Frame 2: both still visible simultaneously
        {"class_name": "handgun", "confidence": 0.84, "bbox": [54, 102, 124, 172], "holder_id": 1, "media_time_s": 5.1, "timestamp": 1005.1, "frame_index": 11},
        {"class_name": "knife", "confidence": 0.76, "bbox": [524, 202, 604, 292], "holder_id": 2, "media_time_s": 5.1, "timestamp": 1005.1, "frame_index": 11},
    ]
    grouped = group_weapon_detections(items)
    assert len(grouped) == 2
    labels = sorted(w["type"] for w in grouped)
    assert labels == ["handgun", "knife"]


def test_same_frame_overlapping_dual_class_or_crop_merges_to_one():
    items = [
        {"class_name": "handgun", "confidence": 0.65, "bbox": [100, 100, 180, 170], "holder_id": 2, "media_time_s": 7.5, "timestamp": 1007.5, "frame_index": 225},
        {"class_name": "handgun", "confidence": 0.68, "bbox": [102, 102, 182, 172], "holder_id": 2, "media_time_s": 7.6, "timestamp": 1007.6, "frame_index": 228},
        # Same frame, strongly overlapping stray 'knife' box on the exact same physical handgun
        {"class_name": "knife", "confidence": 0.70, "bbox": [104, 104, 176, 168], "holder_id": 2, "media_time_s": 7.6, "timestamp": 1007.6, "frame_index": 228},
        {"class_name": "handgun", "confidence": 0.64, "bbox": [105, 103, 183, 173], "holder_id": 2, "media_time_s": 7.7, "timestamp": 1007.7, "frame_index": 231},
    ]
    grouped = group_weapon_detections(items)
    assert len(grouped) == 1
    assert grouped[0]["type"] == "handgun"
    assert grouped[0]["holder_id"] == 2
    assert grouped[0]["detections_count"] == 4


def test_csv_and_pdf_exports_render_grouped_weapons_table():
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
    assert "# Possible Weapons (one entry per physical weapon)" in csv_text
    assert "handgun,holder #2" in csv_text
    assert "knife" not in csv_text

    pdf_bytes = render_report_pdf(report)
    assert pdf_bytes.startswith(b"%PDF")
