from __future__ import annotations

from types import SimpleNamespace

import numpy as np

from app.events.rules.engine import RuleEngine
from app.vision.types import Detection, HandResult, TrackState, WeaponCandidate
from app.vision.weapons.detector import WeaponDetector, _nms_candidates, _vote_weapon_class


def test_weapon_shown_and_alerted_even_when_unlinked():
    engine = RuleEngine()
    unlinked = WeaponCandidate(
        bbox=(50, 50, 120, 90),
        class_name="knife",
        group_type="sharp",
        length_class="short",
        confidence=0.72,
        linked_track_id=None,
        linked_hand="unlinked",
        source_model="coco_proxy_hand_crop",
        consecutive_hits=6,
        window_size=10,
    )
    events = engine.evaluate(1, "Cam1", 640, 480, [], [unlinked], [], 1.0)
    wp_events = [e for e in events if e["event_type"] == "weapon_held"]
    assert len(wp_events) == 1
    assert wp_events[0]["track_ids"] == []
    assert "not linked to a hand" in wp_events[0]["explanation"]["reason"]


def test_weapon_hand_crop_runs_and_maps_coords_with_nms():
    class _FakeBoxes:
        def __init__(self, arr):
            import torch
            self.xyxy = torch.tensor(arr, dtype=torch.float32)
            self.conf = torch.tensor([0.82], dtype=torch.float32)
            self.cls = torch.tensor([43], dtype=torch.float32)  # COCO knife

    class _FakeProxy:
        def predict(self, source, conf, imgsz, device, verbose):
            # Returns box relative to the enlarged hand crop
            return [SimpleNamespace(boxes=_FakeBoxes([[10, 10, 50, 40]]), names={43: "knife"})]

    wd = WeaponDetector(proxy_yolo_model=_FakeProxy())
    # Explicitly test proxy hand-crop path even when custom ml/models/weapons.pt exists
    wd._model = None
    wd.coco_proxy_enabled = True
    frame = np.zeros((480, 640, 3), dtype=np.uint8)
    person = TrackState(
        track_id=1,
        class_name="person",
        bbox=(200, 100, 320, 400),
        confidence=0.95,
        foot_point=(260, 400),
        center=(260, 250),
        height_px=300,
        first_seen=0.0,
        last_seen=0.0,
        hands=[HandResult(track_id=1, handedness="Right", landmarks=[(290, 220)], wrist_px=(290, 220), raised=False)],
    )
    raw_candidates = []
    res = wd.detect(frame, [], [person], raw_out=raw_candidates)
    assert len(res) == 1
    assert res[0].class_name == "knife"
    assert res[0].source_model == "coco_proxy_hand_crop"
    assert raw_candidates[0]["class_name"] == "knife"
    assert raw_candidates[0]["source"] == "hand_crop"
    assert raw_candidates[0]["object_id"] == res[0].object_id
    # Crop origin was around (290 - 75, 220 - 75) = (215, 145); box mapped back into full frame!
    assert res[0].bbox[0] > 200
    assert res[0].bbox[1] > 100

    # Overlapping full-frame + hand-crop boxes deduplicate via NMS keeping highest confidence
    merged = _nms_candidates([
        ((220, 150, 260, 180), "knife", "sharp", "short", 0.55, "coco_proxy"),
        ((222, 152, 262, 182), "knife", "sharp", "short", 0.82, "coco_proxy_hand_crop"),
    ])
    assert len(merged) == 1
    assert merged[0][4] == 0.82


def test_class_agnostic_nms_handles_nested_boxes_and_preserves_separate_objects():
    merged = _nms_candidates([
        ((10, 10, 100, 100), "handgun", "firearm", "short", 0.65, "full_frame"),
        ((20, 20, 32, 32), "knife", "sharp", "short", 0.81, "hand_crop"),
        ((140, 20, 180, 60), "bat", "blunt", "long", 0.74, "full_frame"),
        ((10, 150, 60, 200), "handgun", "firearm", "short", 0.77, "full_frame"),
        ((26, 150, 76, 200), "knife", "sharp", "short", 0.70, "hand_crop"),
    ])
    assert len(merged) == 4
    assert {item[1] for item in merged} == {"handgun", "knife", "bat"}


def test_weapon_class_vote_marks_close_scores_for_review():
    label, scores = _vote_weapon_class(
        [{"handgun": 0.72}, {"handgun": 0.42, "knife": 0.40}, {"knife": 0.70}],
        ambiguity_margin=0.15,
    )
    assert label == "unidentified weapon"
    assert scores["handgun"] == 1.14
    assert scores["knife"] == 1.1


def test_vote_tracks_two_objects_independently_across_class_changes(monkeypatch):
    class _Boxes:
        def __init__(self, rows):
            import torch

            self.xyxy = torch.tensor([row[:4] for row in rows], dtype=torch.float32)
            self.conf = torch.tensor([row[4] for row in rows], dtype=torch.float32)
            self.cls = torch.tensor([row[5] for row in rows], dtype=torch.float32)

    class _WeaponModel:
        names = {0: "gun", 1: "knife"}

        def predict(self, source, **_kwargs):
            frame_no = int(source[0, 0, 0])
            rows = {
                1: [[10, 10, 40, 40, 0.70, 0], [120, 120, 150, 150, 0.85, 1]],
                2: [[11, 10, 41, 40, 0.60, 0], [11, 10, 41, 40, 0.58, 1], [121, 120, 151, 150, 0.80, 1]],
                3: [[12, 10, 42, 40, 0.70, 1], [122, 120, 152, 150, 0.80, 1]],
            }[frame_no]
            return [SimpleNamespace(boxes=_Boxes(rows), names=self.names)]

    monkeypatch.setattr(WeaponDetector, "_load", lambda self: None)
    detector = WeaponDetector()
    detector._model = _WeaponModel()
    detector.coco_proxy_enabled = False

    results = []
    for frame_no in (1, 2, 3):
        frame = np.zeros((200, 200, 3), dtype=np.uint8)
        frame[0, 0, 0] = frame_no
        results.append(detector.detect(frame, [], [], camera_id=17))

    assert all(len(frame_results) == 2 for frame_results in results)
    first_a = min(results[0], key=lambda wp: wp.bbox[0])
    last_a = min(results[-1], key=lambda wp: wp.bbox[0])
    first_b = max(results[0], key=lambda wp: wp.bbox[0])
    last_b = max(results[-1], key=lambda wp: wp.bbox[0])
    assert first_a.object_id == last_a.object_id
    assert first_b.object_id == last_b.object_id
    assert first_a.object_id != first_b.object_id
    assert first_a.object_key == last_a.object_key
    assert first_a.object_key != first_b.object_key
    assert last_a.class_name == "unidentified weapon"
    assert last_a.review_required
    assert last_b.class_name == "knife"

    restarted_detector = WeaponDetector()
    restarted_detector._model = _WeaponModel()
    restarted_detector.coco_proxy_enabled = False
    restarted_frame = np.zeros((200, 200, 3), dtype=np.uint8)
    restarted_frame[0, 0, 0] = 1
    restarted = restarted_detector.detect(restarted_frame, [], [], camera_id=17)
    restarted_a = min(restarted, key=lambda wp: wp.bbox[0])
    assert restarted_a.object_id == first_a.object_id
    assert restarted_a.object_key != first_a.object_key
    detector.reset_camera(17, reset_ids=True)
    reset_objects = detector.detect(restarted_frame, [], [], camera_id=17)
    reset_a = min(reset_objects, key=lambda wp: wp.bbox[0])
    assert reset_a.object_id == first_a.object_id
    assert reset_a.object_key != first_a.object_key


def test_full_frame_and_hand_crop_class_conflict_becomes_one_review_object(monkeypatch):
    class _Boxes:
        def __init__(self, rows):
            import torch

            self.xyxy = torch.tensor([row[:4] for row in rows], dtype=torch.float32)
            self.conf = torch.tensor([row[4] for row in rows], dtype=torch.float32)
            self.cls = torch.tensor([row[5] for row in rows], dtype=torch.float32)

    class _WeaponModel:
        names = {0: "gun", 1: "knife"}

        def predict(self, source, **_kwargs):
            rows = [[225, 155, 265, 185, 0.75, 0]] if source.shape[1] > 300 else [[10, 10, 50, 40, 0.72, 1]]
            return [SimpleNamespace(boxes=_Boxes(rows), names=self.names)]

    monkeypatch.setattr(WeaponDetector, "_load", lambda self: None)
    detector = WeaponDetector()
    detector._model = _WeaponModel()
    detector.coco_proxy_enabled = False
    frame = np.zeros((480, 640, 3), dtype=np.uint8)
    person = TrackState(
        track_id=3,
        class_name="person",
        bbox=(200, 100, 320, 400),
        confidence=0.95,
        foot_point=(260, 400),
        center=(260, 250),
        height_px=300,
        first_seen=0.0,
        last_seen=0.0,
        hands=[HandResult(track_id=3, handedness="Right", landmarks=[], wrist_px=(290, 220))],
    )
    raw_candidates = []

    result = detector.detect(frame, [], [person], camera_id=23, raw_out=raw_candidates)

    assert len(result) == 1
    assert result[0].class_name == "unidentified weapon"
    assert result[0].review_required
    assert result[0].class_scores == {"handgun": 0.75, "knife": 0.72}
    assert {candidate["source"] for candidate in raw_candidates} == {"full_frame", "hand_crop"}
    assert {candidate["object_id"] for candidate in raw_candidates} == {result[0].object_id}


def test_large_box_cannot_match_a_distant_object_across_the_frame(monkeypatch):
    class _Boxes:
        def __init__(self, row):
            import torch

            self.xyxy = torch.tensor([row[:4]], dtype=torch.float32)
            self.conf = torch.tensor([row[4]], dtype=torch.float32)
            self.cls = torch.tensor([row[5]], dtype=torch.float32)

    class _WeaponModel:
        names = {0: "gun", 1: "knife"}

        def predict(self, source, **_kwargs):
            frame_no = int(source[0, 0, 0])
            row = [0, 0, 500, 500, 0.8, 0] if frame_no == 1 else [700, 700, 750, 750, 0.8, 1]
            return [SimpleNamespace(boxes=_Boxes(row), names=self.names)]

    monkeypatch.setattr(WeaponDetector, "_load", lambda self: None)
    detector = WeaponDetector()
    detector._model = _WeaponModel()
    detector.coco_proxy_enabled = False

    objects_by_frame = []
    for frame_no in (1, 2):
        frame = np.zeros((800, 800, 3), dtype=np.uint8)
        frame[0, 0, 0] = frame_no
        objects_by_frame.append(detector.detect(frame, [], [], camera_id=41))

    assert objects_by_frame[0][0].object_id != objects_by_frame[1][0].object_id
