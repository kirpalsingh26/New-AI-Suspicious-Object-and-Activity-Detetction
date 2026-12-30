from __future__ import annotations

import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "backend"))

from app.vision.sources import discovery


def test_reordering_unplug_and_replug_never_falls_back_to_builtin(monkeypatch):
    monkeypatch.setattr(discovery, "is_macos", lambda: True)

    uid_int = "6C707041-BUILTIN"
    uid_ext = "0x142000-EXTERNAL"

    # 1. External webcam plugged in at index 1
    monkeypatch.setattr(
        discovery,
        "list_avfoundation_video_devices",
        lambda: ([{"index": 0, "name": "MacBook Pro Camera"}, {"index": 1, "name": "Logitech C920"}], False),
    )
    monkeypatch.setattr(
        discovery,
        "list_system_profiler_cameras",
        lambda: [
            {"name": "MacBook Pro Camera", "unique_id": uid_int},
            {"name": "Logitech C920", "unique_id": uid_ext},
        ],
    )
    idx, err, denied = discovery.resolve_webcam_index(
        preferred_index=1, expected_name="Logitech C920", expected_unique_id=uid_ext
    )
    assert (idx, err, denied) == (1, "", False)

    # 2. UNPLUGGED: only built-in camera remains at index 0 -> MUST return Camera disconnected, NEVER index 0!
    monkeypatch.setattr(
        discovery,
        "list_avfoundation_video_devices",
        lambda: ([{"index": 0, "name": "MacBook Pro Camera"}], False),
    )
    monkeypatch.setattr(
        discovery,
        "list_system_profiler_cameras",
        lambda: [{"name": "MacBook Pro Camera", "unique_id": uid_int}],
    )
    idx2, err2, denied2 = discovery.resolve_webcam_index(
        preferred_index=1, expected_name="Logitech C920", expected_unique_id=uid_ext
    )
    assert idx2 is None
    assert err2 == "Camera disconnected"
    assert denied2 is False

    # 3. REPLUGGED AT DIFFERENT INDEX (index 2, or even swapped to index 0!) -> resolves strictly by unique_id!
    monkeypatch.setattr(
        discovery,
        "list_avfoundation_video_devices",
        lambda: ([{"index": 0, "name": "Logitech C920"}, {"index": 1, "name": "MacBook Pro Camera"}], False),
    )
    monkeypatch.setattr(
        discovery,
        "list_system_profiler_cameras",
        lambda: [
            {"name": "MacBook Pro Camera", "unique_id": uid_int},
            {"name": "Logitech C920", "unique_id": uid_ext},
        ],
    )
    idx3, err3, denied3 = discovery.resolve_webcam_index(
        preferred_index=1, expected_name="Logitech C920", expected_unique_id=uid_ext
    )
    assert (idx3, err3, denied3) == (0, "", False)


def test_permission_denied_returns_clear_macos_message(monkeypatch):
    monkeypatch.setattr(discovery, "is_macos", lambda: True)
    monkeypatch.setattr(discovery, "list_avfoundation_video_devices", lambda: ([], True))
    monkeypatch.setattr(discovery, "list_system_profiler_cameras", lambda: [])

    idx, err, denied = discovery.resolve_webcam_index(
        preferred_index=0, expected_name="Logitech C920", expected_unique_id="ext-1"
    )
    assert idx is None
    assert denied is True
    assert "system settings" in err.lower()
    assert "camera" in err.lower()


def test_preview_releases_camera_and_saves_no_snapshot(monkeypatch):
    released = {"count": 0}
    dummy_frame = np.full((240, 320, 3), 120, dtype=np.uint8)

    class _FakeCap:
        def __init__(self, idx, backend=0):
            self.idx = idx

        def isOpened(self):
            return True

        def read(self):
            return True, dummy_frame.copy()

        def release(self):
            released["count"] += 1

    monkeypatch.setattr(discovery, "is_macos", lambda: False)
    monkeypatch.setattr(discovery.cv2, "VideoCapture", _FakeCap)
    evidence_dir = Path(__file__).resolve().parents[1] / "data" / "evidence"
    before = set(evidence_dir.glob("*")) if evidence_dir.exists() else set()

    jpg, err, code = discovery.capture_preview_jpeg(index=1)
    assert code == 200
    assert err == ""
    assert jpg is not None and jpg[:2] == b"\xff\xd8"  # valid JPEG magic bytes
    assert released["count"] == 1  # ALWAYS released!

    after = set(evidence_dir.glob("*")) if evidence_dir.exists() else set()
    assert before == after  # ZERO snapshots saved!
