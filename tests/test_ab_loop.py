from __future__ import annotations

import hashlib
import tempfile
import time
from pathlib import Path

import cv2
import numpy as np
import pytest

from app.vision.sources.capture import VideoSourceWorker


def _make_video(duration_s: float, fps: float, size: tuple[int, int] = (160, 120)) -> Path:
    tmp = tempfile.NamedTemporaryFile(suffix=".mp4", delete=False)
    path = Path(tmp.name)
    tmp.close()
    w, h = size
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
    total = int(round(duration_s * fps))
    for i in range(total):
        frame = np.full((h, w, 3), (i * 7) % 256, dtype=np.uint8)
        cv2.putText(frame, str(i), (10, 40), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (255, 255, 255), 2)
        writer.write(frame)
    writer.release()
    return path


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def test_ab_loop_single_frame_hold_and_file_unchanged():
    vid = _make_video(duration_s=3.0, fps=10.0)
    orig_hash = _sha256(vid)
    worker = VideoSourceWorker(camera_id=101, source_type="file", source_uri=str(vid), queue_size=4, target_fps=30.0)
    try:
        worker.start()
        assert worker.get_latest(timeout=3.0) is not None

        # Reject End < Start
        with pytest.raises(ValueError):
            worker.set_ab_loop(None, 2.0, 1.0)

        # Single-frame range (Start == End) auto-enables loop and holds that exact frame still
        st = worker.set_ab_loop(None, 1.0, 1.0)
        assert st["loop_enabled"] is True
        assert st["single_frame_hold"] is True
        pkt_hold = worker.get_latest(timeout=2.0)
        assert pkt_hold is not None
        assert pkt_hold.media_time_s == pytest.approx(1.0, abs=0.11)

        # Wait briefly: must NOT advance past the held frame
        time.sleep(0.35)
        assert worker.timeline_state()["current_frame"] == 10
        assert _sha256(vid) == orig_hash
    finally:
        worker.stop()
        vid.unlink(missing_ok=True)


def test_ab_loop_0_1s_range_30fps_stays_inside_and_wraps():
    # 0.1s at 30 fps = 3 frames (previously rejected by 0.5s minimum!)
    vid = _make_video(duration_s=2.0, fps=30.0)
    orig_hash = _sha256(vid)
    worker = VideoSourceWorker(camera_id=103, source_type="file", source_uri=str(vid), queue_size=4, target_fps=30.0)
    try:
        worker.start()
        assert worker.get_latest(timeout=3.0) is not None
        st = worker.set_ab_loop(None, 0.5, 0.6)
        assert st["loop_enabled"] is True
        assert st["single_frame_hold"] is False

        saw_wrap = False
        deadline = time.monotonic() + 5.0
        while time.monotonic() < deadline and not saw_wrap:
            p = worker.get_latest(timeout=0.5)
            if p and p.media_time_s is not None and p.seek_epoch >= st["seek_epoch"]:
                # Every emitted frame inside the loop stays within [0.46, 0.64]
                assert 0.46 <= p.media_time_s <= 0.64, f"Escaped 0.1s loop: {p.media_time_s}"
                if worker.timeline_state()["loop_pass"] >= 1:
                    saw_wrap = True
        assert saw_wrap is True
        assert _sha256(vid) == orig_hash
    finally:
        worker.stop()
        vid.unlink(missing_ok=True)


def test_ab_loop_5s_range_speed_and_frame_step():
    vid = _make_video(duration_s=10.0, fps=10.0)
    orig_hash = _sha256(vid)
    worker = VideoSourceWorker(camera_id=102, source_type="file", source_uri=str(vid), queue_size=4, target_fps=30.0)
    try:
        worker.start()
        assert worker.get_latest(timeout=3.0) is not None

        # Verify all requested playback speeds
        for spd in (0.1, 0.25, 0.5, 1.0):
            s = worker.set_speed(spd)
            assert s["playback_speed"] == spd

        # Set 5-second range [2.0, 7.0]; auto-enables Loop and jumps into range
        st = worker.set_ab_loop(None, 2.0, 7.0)
        assert st["loop_enabled"] is True
        p = worker.get_latest(timeout=2.0)
        assert p is not None and p.media_time_s is not None
        assert 1.9 <= p.media_time_s <= 7.1

        # Step -1f then +1f cleanly
        sp1 = worker.step_frames(-1)
        ep1 = sp1["seek_epoch"]
        p1 = None
        for _ in range(10):
            c = worker.get_latest(timeout=1.0)
            if c and c.seek_epoch == ep1:
                p1 = c
                break
        assert p1 is not None and p1.media_time_s is not None

        sp2 = worker.step_frames(1)
        ep2 = sp2["seek_epoch"]
        p2 = None
        for _ in range(10):
            c = worker.get_latest(timeout=1.0)
            if c and c.seek_epoch == ep2:
                p2 = c
                break
        assert p2 is not None and p2.media_time_s is not None
        assert p2.media_time_s > p1.media_time_s

        # Clear disables loop
        cleared = worker.clear_ab_loop()
        assert cleared["loop_enabled"] is False
        assert cleared["loop_start_s"] is None
        assert _sha256(vid) == orig_hash
    finally:
        worker.stop()
        vid.unlink(missing_ok=True)
