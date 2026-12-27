from __future__ import annotations

from types import SimpleNamespace

import numpy as np

from app.events.rules.engine import RuleEngine
from app.vision.types import Detection, HandResult, TrackState, WeaponCandidate
from app.vision.weapons.detector import WeaponDetector, _nms_candidates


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
    res = wd.detect(frame, [], [person])
    assert len(res) == 1
    assert res[0].class_name == "knife"
    assert res[0].source_model == "coco_proxy_hand_crop"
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
