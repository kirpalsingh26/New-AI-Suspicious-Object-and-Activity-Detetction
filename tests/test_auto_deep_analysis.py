from __future__ import annotations

import sys
import threading
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "backend"))

from app.core.config import env_settings
from app.services.deep_analysis import (
    DeepVideoAnalyzer,
    _run_blind_gemini,
    build_final_persons,
    compute_file_sha256,
)


def test_build_final_persons_one_per_person_and_needs_review():
    # Gemini disabled / local-only -> weapon holder marked 'needs review', unarmed marked 'needs review' (no Gemini check)
    persons = build_final_persons(
        person_weapon_votes={
            1: {"gun": {"score_sum": 5.0, "max_conf": 0.72, "hits": 8}},
        },
        person_frames_seen={1: 20, 2: 18},
        final_objects=[
            {
                "object_id": 1,
                "final_label": "gun",
                "holder_id": 1,
                "confidence": 0.72,
                "status": "needs review",
                "gemini_label": "unavailable",
            }
        ],
        gemini_result={"status": "over_limit", "display": "Local models only (Gemini daily limit reached: 50/50)"},
    )
    assert len(persons) == 2
    p1 = next(p for p in persons if p["person_id"] == 1)
    p2 = next(p for p in persons if p["person_id"] == 2)
    assert p1["final_label"] == "gun"
    assert p1["status"] == "needs review"
    assert p2["final_label"] == "none"
    assert p2["status"] == "needs review"


def test_run_blind_gemini_off_and_over_limit_fallbacks(monkeypatch):
    res_off = _run_blind_gemini([], [], use_gemini=False)
    assert res_off["local_only"] is True
    assert "local models only" in res_off["display"].lower()

    monkeypatch.setattr(env_settings, "gemini_api_key", "fake-key")

    class _ExhaustedVerifier:
        def reserve_call(self):
            return False, 50, 50

    res_lim = _run_blind_gemini([], [], use_gemini=True, gemini_verifier=_ExhaustedVerifier())
    assert res_lim["status"] == "over_limit"
    assert res_lim["local_only"] is True
    assert "50/50" in res_lim["display"]


def test_deep_analysis_queue_cancel_and_cache_reuse(tmp_path):
    v1 = tmp_path / "same.mp4"
    v1.write_bytes(b"video-content-123")
    v2 = tmp_path / "other.mp4"
    v2.write_bytes(b"video-content-456")
    v3 = tmp_path / "third.mp4"
    v3.write_bytes(b"video-content-789")

    sha1 = compute_file_sha256(v1)
    fake_cache = {
        sha1: {
            "job_id": "DEEP-CACHED",
            "total_frames": 42,
            "gemini_status": "completed",
            "gemini_summary": "Cached summary",
            "final_objects": [],
            "final_persons": [],
            "timeline": [],
            "shot_candidates": [],
            "local_only": False,
            "completed_at": "2026-12-29T00:00:00+00:00",
        }
    }

    analyzer = DeepVideoAnalyzer(pipeline_manager=object())
    analyzer._lookup_cache = lambda sha: fake_cache.get(sha)  # type: ignore[method-assign]

    # Same file reuses cached result immediately
    cached_res = analyzer.start(camera_id=10, video_path=str(v1), use_gemini=True, force=False)
    assert cached_res["status"] == "completed"
    assert cached_res["cached"] is True
    assert cached_res["job_id"] == "DEEP-CACHED"

    # Queue + cancel test: block the worker briefly
    gate = threading.Event()

    def fake_run(camera_id, job_id, video_path, use_gemini, file_sha="", cancel_ev=None):
        gate.wait(timeout=2.0)

    analyzer._run_job = fake_run  # type: ignore[method-assign]
    s1 = analyzer.start(camera_id=11, video_path=str(v2), use_gemini=False, force=True)
    s2 = analyzer.start(camera_id=12, video_path=str(v3), use_gemini=False, force=True)
    assert s1["status"] in {"queued", "running"}
    assert s2["status"] == "queued"

    cancelled = analyzer.cancel(12)
    assert cancelled["status"] == "cancelled"
    gate.set()
    time.sleep(0.05)


def test_upload_auto_triggers_deep_analysis(monkeypatch, tmp_path):
    from fastapi.testclient import TestClient

    from app.core.config import env_settings
    from app.db.database import SessionLocal
    from app.db.models import Camera
    from app.main import app
    from app.services.pipeline import pipeline_manager

    called: list[dict] = []

    def fake_start_cam(*args, **kwargs):
        return None

    def fake_deep_start(camera_id: int, video_path: str, use_gemini: bool = True, force: bool = False):
        called.append({"camera_id": camera_id, "video_path": video_path, "use_gemini": use_gemini})
        return {"status": "queued", "job_id": "DEEP-AUTO"}

    monkeypatch.setattr(pipeline_manager, "start_camera", fake_start_cam)
    monkeypatch.setattr(pipeline_manager.deep_analyzer, "start", fake_deep_start)

    with TestClient(app) as client:
        login = client.post(
            "/api/auth/login",
            json={"username": env_settings.admin_username, "password": env_settings.admin_password},
        )
        assert login.status_code == 200
        headers = {"Authorization": f"Bearer {login.json()['access_token']}"}
        resp = client.post(
            "/api/cameras/upload?name=AutoDeepTest.mp4",
            headers=headers,
            files={"file": ("AutoDeepTest.mp4", b"fake-mp4-bytes", "video/mp4")},
        )
        assert resp.status_code == 201, resp.text
        cam_id = resp.json()["id"]
        try:
            assert len(called) == 1
            assert called[0]["camera_id"] == cam_id
        finally:
            db = SessionLocal()
            try:
                db.query(Camera).filter(Camera.id == cam_id).delete()
                db.commit()
            finally:
                db.close()
