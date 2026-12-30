from __future__ import annotations

import sys
from pathlib import Path

import cv2
import numpy as np
from fastapi.testclient import TestClient

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "backend"))

from app.core.config import env_settings
from app.db.database import Base, SessionLocal, engine
from app.db.models import TrainerFillBatch, TrainerFrameAnnotation, TrainerSample
from app.main import app


def _make_dummy_video(path: Path, n_frames: int = 120, w: int = 160, h: int = 120, fps: float = 10.0) -> None:
    vw = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
    assert vw.isOpened()
    for i in range(n_frames):
        fr = np.full((h, w, 3), 30, dtype=np.uint8)
        cx = int(10 + (i / max(1, n_frames)) * (w - 30))
        cv2.rectangle(fr, (cx, 40), (cx + 20, 70), (0, 200, 255), -1)
        vw.write(fr)
    vw.release()


def test_fill_between_frames_undo_conflicts_and_rules(tmp_path):
    Base.metadata.create_all(bind=engine)
    vp = tmp_path / "punch_clip.mp4"
    _make_dummy_video(vp, n_frames=120)

    sample_id = None
    try:
        with TestClient(app) as client:
            login = client.post(
                "/api/auth/login",
                json={"username": env_settings.admin_username, "password": env_settings.admin_password},
            )
            assert login.status_code == 200
            headers = {"Authorization": f"Bearer {login.json()['access_token']}"}

            # Upload video
            up = client.post(
                "/api/trainer/samples",
                headers=headers,
                data={"task_type": "action", "primary_label": "punching", "description": "test clip"},
                files={"file": ("punch_clip.mp4", vp.read_bytes(), "video/mp4")},
            )
            assert up.status_code == 201, up.text
            sample_id = up.json()["id"]

            # 1. Label frame 1 and frame 10 with SAME label 'punching' + moved boxes
            r1 = client.put(
                f"/api/trainer/samples/{sample_id}/frames/1",
                headers=headers,
                json={
                    "note": "Person throws punch",
                    "labels": ["punching"],
                    "boxes": [{"label": "punching", "x1": 0.10, "y1": 0.20, "x2": 0.30, "y2": 0.60}],
                    "is_negative": False,
                    "include_in_memory": True,
                },
            )
            assert r1.status_code == 200, r1.text

            r10 = client.put(
                f"/api/trainer/samples/{sample_id}/frames/10",
                headers=headers,
                json={
                    "note": "Person throws punch",
                    "labels": ["punching"],
                    "boxes": [{"label": "punching", "x1": 0.46, "y1": 0.20, "x2": 0.66, "y2": 0.60}],
                    "is_negative": False,
                    "include_in_memory": True,
                },
            )
            assert r10.status_code == 200, r10.text

            # 2. Apply fill between frames 1 and 10 -> confirm ALL frames 2..9 saved!
            fill_res = client.post(
                f"/api/trainer/samples/{sample_id}/fill-between",
                headers=headers,
                json={"start_frame": 1, "end_frame": 10, "overwrite_manual": False},
            )
            assert fill_res.status_code == 200, fill_res.text
            body = fill_res.json()
            assert body["status"] == "applied"
            assert body["start_frame"] == 2
            assert body["end_frame"] == 9
            assert body["filled_count"] == 8
            assert body["over_limit_warning"] is False
            assert body["interpolated_boxes"] == 1

            frames = client.get(f"/api/trainer/samples/{sample_id}/frames?include_images=false", headers=headers).json()
            by_idx = {f["frame_idx"]: f for f in frames}
            assert sorted(by_idx.keys()) == list(range(1, 11))
            for fi in range(2, 10):
                row = by_idx[fi]
                assert row["labels"] == ["punching"]
                assert row["note"] == "Person throws punch"
                assert row["suggestion_source"] == "auto_fill"
                assert len(row["approved_boxes"]) == 1
                assert row["approved_boxes"][0]["source"] == "auto"
                expected_x1 = 0.10 + ((fi - 1) / 9.0) * (0.46 - 0.10)
                assert abs(row["approved_boxes"][0]["x1"] - expected_x1) < 0.005

            # 3. UNDO last fill -> frames 2..9 removed, frames 1 & 10 kept!
            undo_res = client.post(f"/api/trainer/samples/{sample_id}/fill-between/undo", headers=headers)
            assert undo_res.status_code == 200, undo_res.text
            assert undo_res.json()["removed_count"] == 8
            after_undo = client.get(f"/api/trainer/samples/{sample_id}/frames?include_images=false", headers=headers).json()
            assert sorted(f["frame_idx"] for f in after_undo) == [1, 10]

            # 4. Frame 5 already has a DIFFERENT manual label -> must NOT overwrite without confirm!
            r5 = client.put(
                f"/api/trainer/samples/{sample_id}/frames/5",
                headers=headers,
                json={
                    "note": "Manual note on frame 5",
                    "labels": ["standing"],
                    "boxes": [],
                    "is_negative": False,
                    "include_in_memory": True,
                },
            )
            assert r5.status_code == 200

            conflict = client.post(
                f"/api/trainer/samples/{sample_id}/fill-between",
                headers=headers,
                json={"start_frame": 1, "end_frame": 10, "overwrite_manual": False},
            )
            assert conflict.status_code == 200
            cbody = conflict.json()
            assert cbody["status"] == "needs_overwrite_confirm"
            assert cbody["conflict_frames"] == [5]
            # Confirm frame 5 was NOT overwritten
            check5 = client.get(f"/api/trainer/samples/{sample_id}/frames?include_images=false", headers=headers).json()
            f5 = next(f for f in check5 if f["frame_idx"] == 5)
            assert f5["labels"] == ["standing"]
            assert f5["note"] == "Manual note on frame 5"

            # Now confirm overwrite -> replaces frame 5, and Undo RESTORES frame 5!
            ov = client.post(
                f"/api/trainer/samples/{sample_id}/fill-between",
                headers=headers,
                json={"start_frame": 1, "end_frame": 10, "overwrite_manual": True},
            )
            assert ov.status_code == 200
            assert ov.json()["status"] == "applied"
            assert ov.json()["overwritten_count"] == 1

            undo2 = client.post(f"/api/trainer/samples/{sample_id}/fill-between/undo", headers=headers)
            assert undo2.status_code == 200
            assert undo2.json()["restored_count"] == 1
            after_undo2 = client.get(f"/api/trainer/samples/{sample_id}/frames?include_images=false", headers=headers).json()
            f5_restored = next(f for f in after_undo2 if f["frame_idx"] == 5)
            assert f5_restored["labels"] == ["standing"]
            assert f5_restored["note"] == "Manual note on frame 5"
            assert f5_restored["suggestion_source"] == "human"

            # 5. Different endpoint labels -> refused (400), no fill!
            bad = client.post(
                f"/api/trainer/samples/{sample_id}/fill-between",
                headers=headers,
                json={"start_frame": 1, "end_frame": 5, "overwrite_manual": True},
            )
            assert bad.status_code == 400
            assert "different labels" in bad.json()["detail"].lower()

            # 6. Large gap (> 100 frames) -> over_limit_warning=True with exact frame count!
            r110 = client.put(
                f"/api/trainer/samples/{sample_id}/frames/110",
                headers=headers,
                json={
                    "note": "Person throws punch",
                    "labels": ["punching"],
                    "boxes": [],
                    "is_negative": False,
                    "include_in_memory": True,
                },
            )
            assert r110.status_code == 200
            big = client.post(
                f"/api/trainer/samples/{sample_id}/fill-between",
                headers=headers,
                json={"start_frame": 1, "end_frame": 110, "overwrite_manual": False},
            )
            assert big.status_code == 200
            assert big.json()["gap_count"] == 108
            assert big.json()["over_limit_warning"] is True
    finally:
        if sample_id is not None:
            db = SessionLocal()
            try:
                db.query(TrainerFillBatch).filter(TrainerFillBatch.sample_id == sample_id).delete(synchronize_session=False)
                db.query(TrainerFrameAnnotation).filter(TrainerFrameAnnotation.sample_id == sample_id).delete(synchronize_session=False)
                db.query(TrainerSample).filter(TrainerSample.id == sample_id).delete(synchronize_session=False)
                db.commit()
            finally:
                db.close()
