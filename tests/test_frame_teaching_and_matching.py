from __future__ import annotations

import json
import sys
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np
from fastapi.testclient import TestClient

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "backend"))

from app.core.config import env_settings
from app.db.database import SessionLocal
from app.db.models import TrainerFrameAnnotation, TrainerSample
from app.main import app
from app.services.gemini_gateway import GeminiGateway
from app.services.pipeline import pipeline_manager


def _make_scene_video(path: Path, start: int, end: int, variant: str = "taught", w: int = 320, h: int = 240, fps: float = 10.0) -> None:
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(path), fourcc, fps, (w, h))
    assert writer.isOpened(), f"Failed creating video {path}"
    for i in range(start, end):
        frame = np.zeros((h, w, 3), dtype=np.uint8)
        if variant in {"taught", "trimmed"}:
            # Rich unique textured gradient + moving high-contrast shapes
            frame[:, :] = (30, 80, 140)
            cv2.rectangle(frame, (0, 0), (w // 2, h), (20, 60, 120), -1)
            cv2.rectangle(frame, (w // 2, 0), (w, h // 2), (180, 120, 40), -1)
            cx = int(40 + (i / 30.0) * (w - 80))
            cv2.circle(frame, (cx, h // 2), 28, (240, 240, 255), -1)
            cv2.rectangle(frame, (20, h - 70), (110, h - 20), (40, 220, 60), -1)
            cv2.line(frame, (0, 0), (w, h), (255, 255, 0), 4)
            if variant == "trimmed":
                # Simulate slight re-encoding brightness shift
                frame = np.clip(frame.astype(np.int16) + 6, 0, 255).astype(np.uint8)
        else:
            # Completely different visual scene: checkerboard green/magenta + diagonal inverse
            for y in range(0, h, 40):
                for x in range(0, w, 40):
                    col = (200, 30, 200) if ((x // 40 + y // 40) % 2 == 0) else (20, 20, 20)
                    cv2.rectangle(frame, (x, y), (x + 40, y + 40), col, -1)
            cv2.circle(frame, (w // 2, h // 2), 60 - (i % 20), (0, 255, 255), 5)
            cv2.rectangle(frame, (w - 90, 20), (w - 10, 140), (255, 255, 255), -1)
        writer.write(frame)
    writer.release()


def test_teach_one_video_then_test_same_trimmed_and_different(tmp_path, monkeypatch):
    taught_vid = tmp_path / "taught_video.mp4"
    trimmed_vid = tmp_path / "trimmed_copy.mp4"
    different_vid = tmp_path / "different_video.mp4"

    _make_scene_video(taught_vid, 0, 30, variant="taught", w=320, h=240)
    _make_scene_video(trimmed_vid, 6, 26, variant="trimmed", w=256, h=192)  # trimmed + resized + re-encoded
    _make_scene_video(different_vid, 0, 20, variant="different", w=320, h=240)

    # Mock Gemini gateway on pipeline_manager.gemini_verifier (0 real quota spent)
    orig_gw = pipeline_manager.gemini_verifier.gateway
    mock_payload = {
        "verdict": "not sure",
        "confidence": 0.35,
        "labels": ["unknown"],
        "reason": "Scene differs visually from reference taught video; no clear weapon confirmed.",
        "unsure": True,
    }
    fake_models = SimpleNamespace(
        generate_content=lambda model, contents, config: SimpleNamespace(
            text=json.dumps(mock_payload),
            usage_metadata=SimpleNamespace(prompt_token_count=100, candidates_token_count=25, total_token_count=125),
        )
    )
    monkeypatch.setattr(env_settings, "gemini_api_key", "mock-key-for-test")
    pipeline_manager.gemini_verifier.gateway = GeminiGateway(
        client_factory=lambda _k, _t: SimpleNamespace(models=fake_models)
    )

    sample_id = None
    try:
        with TestClient(app) as client:
            login = client.post(
                "/api/auth/login",
                json={"username": env_settings.admin_username, "password": env_settings.admin_password},
            )
            assert login.status_code == 200
            headers = {"Authorization": f"Bearer {login.json()['access_token']}"}

            # 1. TEACH: Upload taught_video.mp4
            up = client.post(
                "/api/trainer/samples",
                headers=headers,
                data={
                    "task_type": "weapon",
                    "primary_label": "handgun",
                    "description": "Demo taught video: person walks with object near waist",
                },
                files={"file": ("taught_video.mp4", taught_vid.read_bytes(), "video/mp4")},
            )
            assert up.status_code == 201, up.text
            sample_id = up.json()["id"]

            # Save frame #5 directly (autosave PUT)
            sv5 = client.put(
                f"/api/trainer/samples/{sample_id}/frames/5",
                headers=headers,
                json={
                    "note": "Object raised clearly in right hand",
                    "labels": ["handgun", "holding"],
                    "boxes": [{"label": "handgun", "x1": 0.2, "y1": 0.3, "x2": 0.5, "y2": 0.6}],
                    "is_negative": False,
                    "include_in_memory": True,
                },
            )
            assert sv5.status_code == 200, sv5.text

            # Copy previous into frame #8
            cp8 = client.post(f"/api/trainer/samples/{sample_id}/frames/8/copy-previous", headers=headers)
            assert cp8.status_code == 200, cp8.text
            assert cp8.json()["note"] == "Object raised clearly in right hand"

            # Apply to range 10..24 step 2
            rg = client.post(
                f"/api/trainer/samples/{sample_id}/frames/apply-range",
                headers=headers,
                json={
                    "start_frame": 10,
                    "end_frame": 24,
                    "step": 2,
                    "note": "Object held steady while moving right",
                    "labels": ["handgun", "aiming"],
                    "boxes": [{"label": "handgun", "x1": 0.25, "y1": 0.3, "x2": 0.55, "y2": 0.6}],
                    "is_negative": False,
                    "include_in_memory": True,
                },
            )
            assert rg.status_code == 200, rg.text
            assert rg.json()["saved_count"] == 8

            # Delete frame #8 and confirm removal
            d8 = client.delete(f"/api/trainer/samples/{sample_id}/frames/8", headers=headers)
            assert d8.status_code == 204

            # 2. TEST 1: EXACT SAME FILE (hash match)
            t1 = client.post(
                "/api/trainer/test?use_gemini=true",
                headers=headers,
                files={"file": ("taught_video.mp4", taught_vid.read_bytes(), "video/mp4")},
            )
            assert t1.status_code == 200, t1.text
            r1 = t1.json()
            assert r1["mode"] == "exact_hash_match"
            assert r1["source_label"] == "From your saved notes"
            assert r1["is_fresh_detection"] is False
            assert r1["match_score"] == 1.0
            assert len(r1["entries"]) == 9  # frame 5 + 8 range frames (frame 8 deleted)

            # 3. TEST 2: TRIMMED + RESIZED + RE-ENCODED COPY (similarity match)
            t2 = client.post(
                "/api/trainer/test?use_gemini=true",
                headers=headers,
                files={"file": ("trimmed_copy.mp4", trimmed_vid.read_bytes(), "video/mp4")},
            )
            assert t2.status_code == 200, t2.text
            r2 = t2.json()
            assert r2["mode"] == "similarity_match", r2
            assert "From your saved notes" in r2["source_label"]
            assert r2["is_fresh_detection"] is False
            assert r2["match_score"] >= 0.80
            assert r2["matched_frames_count"] >= 2

            # 4. TEST 3: DIFFERENT VIDEO (AI estimate + references used + 'not sure')
            t3 = client.post(
                "/api/trainer/test?use_gemini=true",
                headers=headers,
                files={"file": ("different_video.mp4", different_vid.read_bytes(), "video/mp4")},
            )
            assert t3.status_code == 200, t3.text
            r3 = t3.json()
            assert r3["mode"] == "ai_estimate", r3
            assert r3["source_label"] == "AI estimate"
            assert r3["is_fresh_detection"] is True
            assert r3["verdict"] == "not sure"
            assert r3["unsure"] is True
            assert len(r3["references_used"]) >= 1

            print("\n=== TEST 1 (SAME FILE) ===")
            print(json.dumps({k: r1[k] for k in ["mode", "source_label", "is_fresh_detection", "match_score", "primary_label", "gemini_status"]}, indent=2))
            print(f"entries_returned={len(r1['entries'])}")
            print("\n=== TEST 2 (TRIMMED & RE-ENCODED COPY) ===")
            print(json.dumps({k: r2[k] for k in ["mode", "source_label", "is_fresh_detection", "match_score", "matched_frames_count", "total_sampled_frames", "gemini_status"]}, indent=2))
            print("\n=== TEST 3 (DIFFERENT VIDEO) ===")
            print(json.dumps({k: r3[k] for k in ["mode", "source_label", "is_fresh_detection", "match_score", "verdict", "unsure", "reason", "gemini_status"]}, indent=2))
            print(f"references_used={len(r3['references_used'])}")
    finally:
        pipeline_manager.gemini_verifier.gateway = orig_gw
        if sample_id is not None:
            db = SessionLocal()
            try:
                db.query(TrainerFrameAnnotation).filter(TrainerFrameAnnotation.sample_id == sample_id).delete(synchronize_session=False)
                db.query(TrainerSample).filter(TrainerSample.id == sample_id).delete(synchronize_session=False)
                db.commit()
            finally:
                db.close()
