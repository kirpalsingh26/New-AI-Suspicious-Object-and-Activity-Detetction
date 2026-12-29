from __future__ import annotations

import sys
from pathlib import Path

import cv2
import numpy as np
from fastapi.testclient import TestClient

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "backend"))

from app.core.config import config_manager, env_settings
from app.db.database import SessionLocal
from app.db.models import TrainerFrameAnnotation, TrainerModelVersion, TrainerSample
from app.main import app
from app.services.trainer import split_samples_by_video


def test_split_samples_by_video_has_zero_overlap():
    samples = [
        {"id": 1, "primary_label": "handgun"},
        {"id": 2, "primary_label": "handgun"},
        {"id": 3, "primary_label": "normal"},
        {"id": 4, "primary_label": "normal"},
    ]
    train_ids, val_ids = split_samples_by_video(samples, val_ratio=0.5)
    assert len(train_ids) >= 2
    assert len(val_ids) >= 1
    assert train_ids & val_ids == set()
    assert train_ids | val_ids == {1, 2, 3, 4}


def test_trainer_end_to_end_approval_memory_and_version_guard(tmp_path):
    # Create 4 tiny synthetic images (2 positive, 2 negative)
    def _make_img(name: str, val: int) -> bytes:
        img = np.full((96, 96, 3), val, dtype=np.uint8)
        ok, buf = cv2.imencode(".jpg", img)
        assert ok
        return buf.tobytes()

    orig_action_path = config_manager.get("models.actions.model_path")
    created_sample_ids: list[int] = []
    created_model_ids: list[int] = []

    with TestClient(app) as client:
        login = client.post(
            "/api/auth/login",
            json={"username": env_settings.admin_username, "password": env_settings.admin_password},
        )
        assert login.status_code == 200
        headers = {"Authorization": f"Bearer {login.json()['access_token']}"}

        try:
            # 1. Upload samples
            for name, label, neg, val in [
                ("pos1.jpg", "handgun", False, 220),
                ("pos2.jpg", "handgun", False, 200),
                ("neg1.jpg", "normal", True, 40),
                ("neg2.jpg", "normal", True, 20),
            ]:
                r = client.post(
                    "/api/trainer/samples",
                    headers=headers,
                    data={
                        "task_type": "negative" if neg else "weapon",
                        "primary_label": label,
                        "description": f"Synthetic {label} sample",
                        "is_negative": str(neg).lower(),
                    },
                    files={"file": (name, _make_img(name, val), "image/jpeg")},
                )
                assert r.status_code == 201, r.text
                sid = r.json()["id"]
                created_sample_ids.append(sid)

                # Auto-suggest (local only so no external Gemini call needed)
                sug = client.post(f"/api/trainer/samples/{sid}/suggest?max_frames=1&use_gemini=false", headers=headers)
                assert sug.status_code == 200, sug.text
                frames = sug.json()["frames"]
                assert len(frames) == 1
                # Must start pending approval (NOT approved automatically!)
                assert frames[0]["approved"] is False
                assert frames[0]["approval_status"] == "pending_review"

                # Approve with corrected box (positive) or empty (negative)
                fid = frames[0]["id"]
                app_res = client.post(
                    f"/api/trainer/samples/{sid}/frames/{fid}/approve",
                    headers=headers,
                    json={
                        "label": label,
                        "is_negative": neg,
                        "boxes": [] if neg else [{"label": "handgun", "x1": 0.2, "y1": 0.2, "x2": 0.6, "y2": 0.6}],
                        "include_in_memory": True,
                        "decision": "approved",
                    },
                )
                assert app_res.status_code == 200, app_res.text
                assert app_res.json()["approved"] is True

            # 2. Check stats & Instant Memory
            st = client.get("/api/trainer/stats", headers=headers)
            assert st.status_code == 200
            assert st.json()["approved_frames"] >= 4
            assert st.json()["negatives_count"] >= 2
            assert any("handgun" in w or "normal" in w for w in st.json()["warnings"])

            mem = client.get("/api/trainer/memory", headers=headers)
            assert mem.status_code == 200
            assert len(mem.json()) >= 4

            # 3. Build dataset (strict split by video, zero overlap)
            ds = client.post("/api/trainer/dataset/build", headers=headers, json={"task_type": "weapon"})
            assert ds.status_code == 200, ds.text
            assert ds.json()["overlap_videos"] == []
            assert ds.json()["negatives_count"] >= 2

            # 4. Version compare / approval guard / rollback guard
            db = SessionLocal()
            try:
                fake_a = Path(tmp_path / "m_v1.joblib")
                fake_b = Path(tmp_path / "m_v2.joblib")
                fake_c = Path(tmp_path / "m_worse.joblib")
                fake_a.write_bytes(b"a")
                fake_b.write_bytes(b"b")
                fake_c.write_bytes(b"c")

                m1 = TrainerModelVersion(
                    task_type="action",
                    version_tag="test_act_v1_active",
                    file_path=str(fake_a),
                    status="active",
                    metrics_json={"primary_metric": "f1_macro", "f1_macro": 0.70},
                )
                m2 = TrainerModelVersion(
                    task_type="action",
                    version_tag="test_act_v2_better",
                    file_path=str(fake_b),
                    status="trained",
                    metrics_json={"primary_metric": "f1_macro", "f1_macro": 0.85},
                )
                m3 = TrainerModelVersion(
                    task_type="action",
                    version_tag="test_act_v3_worse",
                    file_path=str(fake_c),
                    status="trained",
                    metrics_json={"primary_metric": "f1_macro", "f1_macro": 0.55},
                )
                db.add_all([m1, m2, m3])
                db.commit()
                for m in (m1, m2, m3):
                    db.refresh(m)
                    created_model_ids.append(m.id)
                m1_id, m2_id, m3_id = m1.id, m2.id, m3.id
            finally:
                db.close()

            # Compare worse -> is_better=False -> activation MUST be refused!
            c3 = client.post(f"/api/trainer/models/{m3_id}/compare", headers=headers)
            assert c3.status_code == 200
            assert c3.json()["is_better"] is False
            refused = client.post(f"/api/trainer/models/{m3_id}/activate", headers=headers, json={"user_approved": True})
            assert refused.status_code == 400

            # Compare better -> requires user_approved=True
            c2 = client.post(f"/api/trainer/models/{m2_id}/compare", headers=headers)
            assert c2.status_code == 200
            assert c2.json()["is_better"] is True
            unapproved = client.post(f"/api/trainer/models/{m2_id}/activate", headers=headers, json={"user_approved": False})
            assert unapproved.status_code == 400

            approved = client.post(f"/api/trainer/models/{m2_id}/activate", headers=headers, json={"user_approved": True})
            assert approved.status_code == 200
            assert approved.json()["status"] == "active"

            # Rollback to m1
            rb = client.post(f"/api/trainer/models/{m1_id}/rollback", headers=headers)
            assert rb.status_code == 200
            assert rb.json()["status"] == "active"
        finally:
            if orig_action_path is not None:
                config_manager.update({"models": {"actions": {"model_path": orig_action_path}}})
            db = SessionLocal()
            try:
                if created_model_ids:
                    db.query(TrainerModelVersion).filter(TrainerModelVersion.id.in_(created_model_ids)).delete(synchronize_session=False)
                if created_sample_ids:
                    db.query(TrainerFrameAnnotation).filter(TrainerFrameAnnotation.sample_id.in_(created_sample_ids)).delete(synchronize_session=False)
                    db.query(TrainerSample).filter(TrainerSample.id.in_(created_sample_ids)).delete(synchronize_session=False)
                db.commit()
            finally:
                db.close()
