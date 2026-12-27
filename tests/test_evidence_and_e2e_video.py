import tempfile
import time
from pathlib import Path

import cv2
import numpy as np

from app.events.evidence.manager import EvidenceManager, _sha256_file
from app.vision.anomaly.detector import AnomalyDetector
from app.vision.face.analyzer import MediaPipeFaceAnalyzer
from app.vision.sources.capture import VideoSourceWorker
from app.vision.types import TrackState


def test_video_source_file_and_offline_missing():
    # Missing file reports offline gracefully
    bad = VideoSourceWorker(camera_id=99, source_type="file", source_uri="data/samples/missing_xyz.mp4", queue_size=2)
    bad.start()
    time.sleep(0.4)
    assert bad.status == "offline"
    bad.stop()

    # Valid temp MP4 file yields frames with camera_id and timestamp
    with tempfile.NamedTemporaryFile(suffix=".mp4", delete=False) as tmp:
        vid_path = Path(tmp.name)
    try:
        w = cv2.VideoWriter(str(vid_path), cv2.VideoWriter_fourcc(*"mp4v"), 10.0, (320, 240))
        for i in range(10):
            frame = np.full((240, 320, 3), i * 20, dtype=np.uint8)
            cv2.rectangle(frame, (20 + i * 5, 60), (80 + i * 5, 180), (0, 255, 0), -1)
            w.write(frame)
        w.release()

        src = VideoSourceWorker(camera_id=42, source_type="file", source_uri=str(vid_path), queue_size=3, target_fps=15.0)
        src.start()
        pkt = src.get_latest(timeout=3.0)
        src.stop()
        assert pkt is not None
        assert pkt.camera_id == 42
        assert pkt.width == 320 and pkt.height == 240
        assert pkt.timestamp > 0
    finally:
        vid_path.unlink(missing_ok=True)


def test_evidence_h264_and_sha256():
    em = EvidenceManager()
    frames = [np.full((120, 160, 3), i * 15, dtype=np.uint8) for i in range(8)]
    with tempfile.NamedTemporaryFile(suffix=".mp4", delete=False) as tmp:
        out = Path(tmp.name)
    try:
        assert em._encode_h264(frames, out, 8.0) is True
        digest = _sha256_file(out)
        assert digest is not None and len(digest) == 64
    finally:
        out.unlink(missing_ok=True)


def test_face_reports_not_visible_on_small_or_blurred_crop():
    analyzer = MediaPipeFaceAnalyzer()
    frame = np.full((480, 640, 3), 128, dtype=np.uint8)  # uniform/blurred -> laplacian=0
    small = TrackState(1, "person", (10, 10, 40, 90), 0.9, (25, 90), (25, 50), 80, 0.0, 0.0)
    blur = TrackState(2, "person", (100, 50, 260, 380), 0.9, (180, 380), (180, 215), 330, 0.0, 0.0)
    res = analyzer.analyze(frame, [small, blur])
    assert res[1].status == "not visible"
    assert res[2].status == "not visible"
    assert analyzer.health().metrics["identity_recognition"] is False
    assert analyzer.health().metrics["emotion_inference"] is False


def test_anomaly_unavailable_until_trained_and_adapts_threshold():
    ad = AnomalyDetector()
    orig = ad.threshold
    assert ad.score(1, [1.0, 0.5, 0.8, 0.0, 0.0]) is None
    assert ad.health().status in {"unavailable", "ready"}
    # Test threshold adaptation in memory then restore
    raised = ad.adapt_threshold("false_alarm")
    assert raised >= orig
    ad.threshold = orig
    from app.core.config import config_manager
    config_manager.update({"models": {"anomaly": {"threshold": orig}}})
