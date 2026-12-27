from __future__ import annotations

from app.services.deep_analysis import (
    _select_key_moments,
    build_blind_gemini_prompt,
    fuse_final_answers,
)


def test_blind_gemini_prompt_contains_no_local_labels():
    prompt = build_blind_gemini_prompt(
        [0.0, 3.0, 6.0],
        [{"reason": "flash_smoke_jump@7.23s", "frames": [{"time_s": 7.2}, {"time_s": 7.23}]}],
    )
    low = prompt.lower()
    assert "not given any local model predictions" in low
    assert "uncertain" in low
    # Must never leak local classification labels in the blind prompt
    assert "cell phone" not in low
    assert "possible weapon" not in low


def test_fuse_agrees_disagrees_and_never_invents_shots_without_gun():
    # 1. Both agree -> confirmed + shot promoted when gun confirmed
    objs, tl = fuse_final_answers(
        local_weapon_votes={"gun": {"score_sum": 12.0, "max_conf": 0.72, "hits": 20, "holder_id": 2}},
        shot_candidates=[{"time_s": 7.23, "frame": 217, "jump": 11.8}, {"time_s": 9.0, "frame": 270, "jump": 10.4}],
        gemini_result={
            "status": "completed",
            "display": "completed",
            "parsed": {
                "summary": "Person holds a handgun and fires twice.",
                "held_objects": [{"object_label": "handgun", "confidence": 0.91, "note": "Clear semi-auto pistol"}],
                "events": [],
                "shots_seen_times_s": [7.2, 9.05],
            },
        },
        burst_thumbs={},
        local_phone_seen=True,
    )
    assert len(objs) == 1
    assert objs[0]["status"] == "confirmed"
    assert "handgun" in objs[0]["final_label"]
    shots = [r for r in tl if "shot" in r["action"]]
    assert len(shots) == 2
    assert all(s["status"] == "confirmed" for s in shots)

    # 2. Disagree (local cell phone, Gemini handgun) -> needs review showing BOTH
    objs2, _ = fuse_final_answers(
        local_weapon_votes={},
        shot_candidates=[],
        gemini_result={
            "status": "completed",
            "display": "completed",
            "parsed": {
                "summary": "Handgun visible.",
                "held_objects": [{"object_label": "handgun", "confidence": 0.88, "note": "Silver slide"}],
                "events": [],
                "shots_seen_times_s": [],
            },
        },
        burst_thumbs={},
        local_phone_seen=True,
    )
    assert len(objs2) == 1
    assert objs2[0]["status"] == "needs review"
    assert objs2[0]["local_label"] == "cell phone"
    assert objs2[0]["gemini_label"] == "handgun"

    # 3. NO gun confirmed anywhere -> NEVER invent gunshot events from brightness jumps!
    objs3, tl3 = fuse_final_answers(
        local_weapon_votes={},
        shot_candidates=[{"time_s": 1.5, "frame": 45, "jump": 15.0}],
        gemini_result={
            "status": "completed",
            "display": "completed",
            "parsed": {
                "summary": "Normal empty room with lamp turning on.",
                "held_objects": [],
                "events": [],
                "shots_seen_times_s": [],
            },
        },
        burst_thumbs={},
        local_phone_seen=False,
    )
    assert objs3 == []
    assert tl3 == []


def test_select_key_moments_prioritizes_flash_and_deduplicates():
    recs = [
        {"frame_idx": i, "time_s": round(i / 30.0, 2), "raw_weapons": [], "object_labels": [], "hand_speed": 0.2}
        for i in range(300)
    ]
    recs[217]["raw_weapons"] = [{"class_name": "handgun", "confidence": 0.8}]
    recs[220]["object_labels"] = ["handgun"]
    moments = _select_key_moments(
        recs,
        [{"frame": 217, "time_s": 7.23, "jump": 11.8}, {"frame": 270, "time_s": 9.0, "jump": 10.4}],
        fps=30.0,
    )
    times = [m["reason"] for m in moments]
    assert any("7.23" in t for t in times)
    assert any("9.0" in t for t in times)


def test_deep_analysis_api_start_status_result_and_errors(monkeypatch, tmp_path):
    """Test POST start, GET status/result, 404 missing camera, and 400 non-file camera."""
    from fastapi.testclient import TestClient

    from app.core.config import env_settings
    from app.db.database import SessionLocal
    from app.db.models import Camera
    from app.main import app
    from app.services.pipeline import pipeline_manager

    # Create a tiny valid placeholder file path (we stub the background job so no GPU contention)
    video_file = tmp_path / "dummy.mp4"
    video_file.write_bytes(b"fake")

    fake_states: dict[int, dict] = {}

    def fake_start(camera_id: int, video_path: str, use_gemini: bool = True):
        st = {
            "status": "running",
            "job_id": "job-test-1",
            "camera_id": camera_id,
            "pass_num": 1,
            "stage": "Pass 1/4: scanning every frame (0/10)",
            "progress_pct": 10,
            "current_frame": 0,
            "total_frames": 10,
            "gemini_status": "pending" if use_gemini else "skipped",
            "final_objects": [],
            "timeline": [],
        }
        fake_states[camera_id] = st
        return st

    def fake_get_state(camera_id: int):
        return fake_states.get(camera_id)

    monkeypatch.setattr(pipeline_manager.deep_analyzer, "start", fake_start)
    monkeypatch.setattr(pipeline_manager.deep_analyzer, "get_state", fake_get_state)

    with TestClient(app) as client:
        login = client.post(
            "/api/auth/login",
            json={"username": env_settings.admin_username, "password": env_settings.admin_password},
        )
        assert login.status_code == 200, login.text
        headers = {"Authorization": f"Bearer {login.json()['access_token']}"}

        # Missing camera -> 404 with explicit "Camera not found" (not generic route "Not Found")
        missing = client.post("/api/cameras/999999/deep-analysis", headers=headers)
        assert missing.status_code == 404
        assert missing.json()["detail"] == "Camera not found"

        # Add a file camera and a webcam camera to DB
        db = SessionLocal()
        try:
            file_cam = Camera(
                name="DeepTestFile",
                source_type="file",
                source_uri=str(video_file),
                location="Test",
                zone_group="default",
                detector_mode="cctv",
                enabled=False,
                status="offline",
            )
            live_cam = Camera(
                name="DeepTestWebcam",
                source_type="webcam",
                source_uri="0",
                location="Test",
                zone_group="default",
                detector_mode="cctv",
                enabled=False,
                status="offline",
            )
            db.add_all([file_cam, live_cam])
            db.commit()
            db.refresh(file_cam)
            db.refresh(live_cam)
            file_cam_id = file_cam.id
            live_cam_id = live_cam.id
        finally:
            db.close()

        try:
            # Non-file camera -> 400
            bad_src = client.post(f"/api/cameras/{live_cam_id}/deep-analysis", headers=headers)
            assert bad_src.status_code == 400
            assert "uploaded video" in bad_src.json()["detail"].lower()

            # Initial GET before starting -> idle
            idle = client.get(f"/api/cameras/{file_cam_id}/deep-analysis", headers=headers)
            assert idle.status_code == 200
            assert idle.json()["status"] == "idle"
            assert idle.json()["progress_pct"] == 0

            # POST start -> running
            started = client.post(f"/api/cameras/{file_cam_id}/deep-analysis?use_gemini=true", headers=headers)
            assert started.status_code == 200
            assert started.json()["status"] == "running"
            assert started.json()["pass_num"] == 1

            # GET status while running
            running = client.get(f"/api/cameras/{file_cam_id}/deep-analysis", headers=headers)
            assert running.status_code == 200
            assert running.json()["status"] == "running"
            assert running.json()["progress_pct"] == 10

            # Transition to completed -> GET returns result
            fake_states[file_cam_id] = {
                "status": "completed",
                "job_id": "job-test-1",
                "camera_id": file_cam_id,
                "pass_num": 4,
                "stage": "Done",
                "progress_pct": 100,
                "total_frames": 10,
                "gemini_status": "unavailable",
                "final_objects": [
                    {
                        "object_id": 1,
                        "final_label": "handgun",
                        "holder_id": 1,
                        "confidence": 0.85,
                        "status": "needs review",
                        "local_label": "handgun",
                        "local_confidence": 0.85,
                        "gemini_label": "unavailable",
                        "gemini_confidence": None,
                        "reason": "Local model only.",
                    }
                ],
                "timeline": [],
            }
            done = client.get(f"/api/cameras/{file_cam_id}/deep-analysis", headers=headers)
            assert done.status_code == 200
            body = done.json()
            assert body["status"] == "completed"
            assert body["progress_pct"] == 100
            assert body["final_objects"][0]["final_label"] == "handgun"
        finally:
            db = SessionLocal()
            try:
                db.query(Camera).filter(Camera.id.in_([file_cam_id, live_cam_id])).delete(synchronize_session=False)
                db.commit()
            finally:
                db.close()
