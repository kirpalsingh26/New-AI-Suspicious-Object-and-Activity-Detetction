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


def test_ab_loop_short_video_and_file_unchanged():
    vid = _make_video(duration_s=3.0, fps=10.0)
    orig_hash = _sha256(vid)
    worker = VideoSourceWorker(camera_id=101, source_type="file", source_uri=str(vid), queue_size=4, target_fps=30.0)
    try:
        worker.start()
        pkt0 = worker.get_latest(timeout=3.0)
        assert pkt0 is not None
        st = worker.timeline_state()
        assert st["supports_seek"] is True
        assert 2.8 <= st["duration_s"] <= 3.2

        # Reject gap < 0.5s
        with pytest.raises(ValueError):
            worker.set_ab_loop(True, 1.0, 1.3)

        # Valid A-B loop [0.5, 1.1]
        worker.set_ab_loop(True, 0.5, 1.1)
        seen_times = []
        wrapped_to_replay = False
        initial_epoch = worker.timeline_state()["seek_epoch"]

        deadline = time.monotonic() + 5.0
        while time.monotonic() < deadline and not wrapped_to_replay:
            pkt = worker.get_latest(timeout=0.5)
            if pkt and pkt.media_time_s is not None:
                seen_times.append(pkt.media_time_s)
                if pkt.seek_epoch > initial_epoch and pkt.is_replay and worker.timeline_state()["loop_pass"] >= 1:
                    wrapped_to_replay = True

        assert wrapped_to_replay is True, f"Expected A-B loop wrap; seen={seen_times}"
        assert worker.timeline_state()["loop_pass"] >= 1

        # Frame-step pauses automatically and moves ±1 frame (matching seek_epoch)
        st_prev = worker.step_frames(-1)
        assert st_prev["paused"] is True
        ep1 = st_prev["seek_epoch"]
        p_step1 = None
        for _ in range(10):
            cand = worker.get_latest(timeout=1.0)
            if cand and cand.seek_epoch == ep1:
                p_step1 = cand
                break
        assert p_step1 is not None and p_step1.media_time_s is not None

        st_next = worker.step_frames(1)
        ep2 = st_next["seek_epoch"]
        p_step2 = None
        for _ in range(10):
            cand = worker.get_latest(timeout=1.0)
            if cand and cand.seek_epoch == ep2:
                p_step2 = cand
                break
        assert p_step2 is not None and p_step2.media_time_s is not None
        assert p_step2.media_time_s > p_step1.media_time_s

        # Clear restores disabled loop state
        cleared = worker.clear_ab_loop()
        assert cleared["loop_enabled"] is False
        assert cleared["loop_start_s"] is None
        assert cleared["loop_end_s"] is None

        # Original file MUST remain bit-for-bit untouched
        assert _sha256(vid) == orig_hash
    finally:
        worker.stop()
        vid.unlink(missing_ok=True)


def test_ab_loop_long_video_fast_seek_and_wrap():
    # 90-second video @ 5 fps = 450 frames
    vid = _make_video(duration_s=90.0, fps=5.0)
    orig_hash = _sha256(vid)
    worker = VideoSourceWorker(camera_id=102, source_type="file", source_uri=str(vid), queue_size=4, target_fps=30.0)
    try:
        worker.start()
        assert worker.get_latest(timeout=3.0) is not None
        assert worker.timeline_state()["duration_s"] >= 88.0

        # Jump straight to 60.0 s in the long video and verify seek lands nearby quickly
        worker.seek_seconds(60.0)
        pkt = worker.get_latest(timeout=2.0)
        assert pkt is not None and pkt.media_time_s is not None
        assert 58.0 <= pkt.media_time_s <= 63.0
        assert pkt.is_replay is False or pkt.seek_epoch >= 1

        # Set A-B loop [55.0, 56.2] -> should jump straight into [55.0, 56.2] and wrap
        worker.set_ab_loop(True, 55.0, 56.2)
        deadline = time.monotonic() + 5.0
        saw_loop_wrap = False
        while time.monotonic() < deadline and not saw_loop_wrap:
            p = worker.get_latest(timeout=0.5)
            if p and worker.timeline_state()["loop_pass"] >= 1 and p.is_replay:
                saw_loop_wrap = True
        assert saw_loop_wrap is True
        assert _sha256(vid) == orig_hash
    finally:
        worker.stop()
        vid.unlink(missing_ok=True)
