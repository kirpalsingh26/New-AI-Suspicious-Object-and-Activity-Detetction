import numpy as np

from app.vision.track.bytetrack_tracker import ByteTrackTracker
from app.vision.types import Detection


def test_bytetrack_assigns_stable_ids():
    tracker = ByteTrackTracker(track_thresh=0.35, track_buffer=10, match_thresh=0.8)
    frame = np.zeros((480, 640, 3), dtype=np.uint8)

    # Person A moves right, Person B moves left across 10 frames
    ids_a, ids_b = [], []
    for i in range(10):
        dets = [
            Detection(bbox=(50 + i * 10, 100, 110 + i * 10, 260), confidence=0.85, class_id=0, class_name="person"),
            Detection(bbox=(400 - i * 8, 120, 460 - i * 8, 280), confidence=0.80, class_id=0, class_name="person"),
        ]
        tracks = tracker.update(frame, dets, timestamp=1000.0 + i * 0.1)
        assert len(tracks) == 2
        left_track = min(tracks, key=lambda t: t.center[0])
        right_track = max(tracks, key=lambda t: t.center[0])
        ids_a.append(left_track.track_id)
        ids_b.append(right_track.track_id)

    assert len(set(ids_a)) == 1
    assert len(set(ids_b)) == 1
    assert ids_a[0] != ids_b[0]


def test_bytetrack_recovers_low_conf_detection():
    tracker = ByteTrackTracker(track_thresh=0.4, track_buffer=10, match_thresh=0.8)
    frame = np.zeros((480, 640, 3), dtype=np.uint8)

    t1 = tracker.update(
        frame,
        [Detection(bbox=(100, 100, 160, 260), confidence=0.9, class_id=0, class_name="person")],
        timestamp=1.0,
    )
    tid = t1[0].track_id

    # Drop to low confidence below track_thresh (still above low_thresh)
    t2 = tracker.update(
        frame,
        [Detection(bbox=(105, 100, 165, 260), confidence=0.25, class_id=0, class_name="person")],
        timestamp=1.1,
    )
    assert len(t2) == 1
    assert t2[0].track_id == tid
