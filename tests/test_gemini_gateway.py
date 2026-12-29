from __future__ import annotations

import json
import sys
import threading
import time
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "backend"))

from app.core.config import config_manager, env_settings
from app.db.database import Base, SessionLocal, engine
from app.db.models import DeepAnalysisCache, GeminiRequestLog, GeminiUsage
from app.services.deep_analysis import DeepVideoAnalyzer, _run_blind_gemini, compute_file_sha256
from app.services.gemini_gateway import GeminiGateway, is_daily_quota_error, parse_retry_delay_seconds
from pydantic import BaseModel


class _TestSchema(BaseModel):
    answer: str


class _FakeModels:
    def __init__(self, handler):
        self._handler = handler
        self.calls = 0

    def generate_content(self, model, contents, config):
        self.calls += 1
        return self._handler(self.calls, model, contents, config)


class _FakeClient:
    def __init__(self, models):
        self.models = models


def _clean_gemini_tables():
    Base.metadata.create_all(bind=engine)
    db = SessionLocal()
    try:
        db.query(GeminiRequestLog).delete()
        db.query(GeminiUsage).delete()
        db.commit()
    finally:
        db.close()


def _make_fake_response(text: str, pt: int = 120, ot: int = 30, tt: int = 150):
    return SimpleNamespace(
        text=text,
        usage_metadata=SimpleNamespace(
            prompt_token_count=pt,
            candidates_token_count=ot,
            total_token_count=tt,
        ),
    )


def _dummy_overview():
    return [{"time_s": 0.0, "frame": np.full((64, 64, 3), 100, dtype=np.uint8)}]


def test_single_video_capped_at_2_requests_and_logs_tokens_no_key(monkeypatch):
    _clean_gemini_tables()
    fake_secret = "AIzaSECRET_SHOULD_NEVER_APPEAR_IN_LOGS"
    monkeypatch.setattr(env_settings, "gemini_api_key", fake_secret)
    monkeypatch.setitem(config_manager._data["models"]["gemini_verifier"], "per_minute_call_limit", 10)
    monkeypatch.setitem(config_manager._data["models"]["gemini_verifier"], "daily_call_limit", 20)

    slept: list[float] = []
    now_box = [time.time()]

    def fake_sleep(s: float) -> None:
        slept.append(s)
        now_box[0] += s + 0.05

    def handler(call_num, model, contents, config):
        if call_num == 1:
            raise RuntimeError(f"429 Too Many Requests; retry in 2s (echo {fake_secret})")
        return _make_fake_response(json.dumps({"answer": "ok"}), pt=200, ot=40, tt=240)

    fake_models = _FakeModels(handler)
    gw = GeminiGateway(
        client_factory=lambda _k, _t: _FakeClient(fake_models),
        sleep_fn=fake_sleep,
        clock_fn=lambda: now_box[0],
    )

    res = gw.generate_json(
        purpose="deep_analysis",
        contents=["test"],
        response_schema=_TestSchema,
        job_id="JOB-CAP-1",
        max_requests=5,  # intentionally > 2 -> gateway MUST clamp to <= 2!
        allow_retry=True,
    )
    assert res.ok is True
    assert fake_models.calls == 2
    assert res.attempts_made == 2
    assert slept == [2.0]  # respected server retry delay!
    assert res.total_tokens == 240

    logs = gw.recent_logs(limit=10)
    assert len(logs) == 2
    assert logs[0]["status"] == "ok"
    assert logs[0]["total_tokens"] == 240
    assert logs[1]["status"] == "rate_limited_429"
    assert logs[1]["retry_after_s"] == 2.0
    # API key MUST NEVER appear anywhere in logs
    for row in logs:
        assert fake_secret not in json.dumps(row)


def test_daily_quota_429_never_retries_and_persists_across_restart(monkeypatch):
    _clean_gemini_tables()
    monkeypatch.setattr(env_settings, "gemini_api_key", "test-key-daily")
    monkeypatch.setitem(config_manager._data["models"]["gemini_verifier"], "per_minute_call_limit", 10)
    monkeypatch.setitem(config_manager._data["models"]["gemini_verifier"], "daily_call_limit", 20)

    def handler(call_num, model, contents, config):
        raise RuntimeError("429 Quota exceeded for quota metric GenerateRequestsPerDayPerProjectPerModel-FreeTier")

    fake_models = _FakeModels(handler)
    gw1 = GeminiGateway(client_factory=lambda _k, _t: _FakeClient(fake_models), sleep_fn=lambda _s: None)
    assert is_daily_quota_error(RuntimeError("GenerateRequestsPerDayPerProjectPerModel")) is True

    res1 = gw1.generate_json(
        purpose="deep_analysis",
        contents=["test"],
        response_schema=_TestSchema,
        max_requests=2,
        allow_retry=True,
    )
    assert res1.ok is False
    assert res1.status == "daily_quota_exhausted"
    assert fake_models.calls == 1  # NEVER retried!

    # Simulate backend restart with a brand-new GeminiGateway instance
    gw2 = GeminiGateway(client_factory=lambda _k, _t: _FakeClient(fake_models), sleep_fn=lambda _s: None)
    res2 = gw2.generate_json(
        purpose="live_camera_check",
        contents=["test"],
        response_schema=_TestSchema,
        max_requests=2,
        allow_retry=True,
    )
    assert res2.ok is False
    assert res2.status == "daily_quota_exhausted"
    assert fake_models.calls == 1  # Still blocked after restart!


def test_rpm_limit_persists_across_restart(monkeypatch):
    _clean_gemini_tables()
    monkeypatch.setattr(env_settings, "gemini_api_key", "test-key-rpm")
    orig_rpm = config_manager.get("models.gemini_verifier.per_minute_call_limit", 4)
    orig_rpd = config_manager.get("models.gemini_verifier.daily_call_limit", 18)
    monkeypatch.setitem(config_manager._data["models"]["gemini_verifier"], "per_minute_call_limit", 2)
    monkeypatch.setitem(config_manager._data["models"]["gemini_verifier"], "daily_call_limit", 20)

    try:
        fake_models = _FakeModels(lambda _c, _m, _ct, _cfg: _make_fake_response(json.dumps({"answer": "ok"})))
        gw1 = GeminiGateway(client_factory=lambda _k, _t: _FakeClient(fake_models))
        assert gw1.generate_json(purpose="p1", contents=["a"], response_schema=_TestSchema).ok is True
        assert gw1.generate_json(purpose="p2", contents=["b"], response_schema=_TestSchema).ok is True

        # New gateway instance (simulates restart) must still see 2/2 RPM used
        gw2 = GeminiGateway(client_factory=lambda _k, _t: _FakeClient(fake_models))
        blocked = gw2.generate_json(purpose="p3", contents=["c"], response_schema=_TestSchema)
        assert blocked.ok is False
        assert blocked.status == "blocked_rpm"
        assert fake_models.calls == 2
    finally:
        config_manager._data["models"]["gemini_verifier"]["per_minute_call_limit"] = orig_rpm
        config_manager._data["models"]["gemini_verifier"]["daily_call_limit"] = orig_rpd


def test_timeout_respects_max_2_attempts(monkeypatch):
    _clean_gemini_tables()
    monkeypatch.setattr(env_settings, "gemini_api_key", "test-key-timeout")
    monkeypatch.setitem(config_manager._data["models"]["gemini_verifier"], "per_minute_call_limit", 10)
    monkeypatch.setitem(config_manager._data["models"]["gemini_verifier"], "daily_call_limit", 20)

    slept: list[float] = []

    def handler(call_num, model, contents, config):
        raise TimeoutError("Request timed out waiting for Gemini")

    fake_models = _FakeModels(handler)
    gw = GeminiGateway(
        client_factory=lambda _k, _t: _FakeClient(fake_models),
        sleep_fn=lambda s: slept.append(s),
    )
    res = gw.generate_json(
        purpose="deep_analysis",
        contents=["x"],
        response_schema=_TestSchema,
        max_requests=2,
        allow_retry=True,
    )
    assert res.ok is False
    assert res.status == "timeout"
    assert fake_models.calls == 2
    assert res.attempts_made == 2


def test_duplicate_upload_simultaneous_upload_and_invalid_file(tmp_path):
    _clean_gemini_tables()
    # Invalid files (missing and empty) -> 0 jobs, 0 Gemini calls
    analyzer = DeepVideoAnalyzer(pipeline_manager=object())
    missing_res = analyzer.start(camera_id=901, video_path=str(tmp_path / "does_not_exist.mp4"), use_gemini=True)
    assert missing_res["status"] == "error"
    assert missing_res["gemini_requests_made"] == 0

    empty_file = tmp_path / "empty.mp4"
    empty_file.write_bytes(b"")
    empty_res = analyzer.start(camera_id=902, video_path=str(empty_file), use_gemini=True)
    assert empty_res["status"] == "error"
    assert empty_res["gemini_requests_made"] == 0

    # Valid placeholder bytes for SHA-256 dedup & simultaneous upload test
    same_vid = tmp_path / "dup.mp4"
    same_vid.write_bytes(b"unique-video-payload-999")
    sha = compute_file_sha256(same_vid)

    gate = threading.Event()
    started_evt = threading.Event()
    run_calls = 0

    def fake_run(camera_id, job_id, video_path, use_gemini, file_sha="", cancel_ev=None):
        nonlocal run_calls
        run_calls += 1
        started_evt.set()
        gate.wait(timeout=2.0)
        analyzer._save_cache(
            file_sha,
            {
                "job_id": job_id,
                "total_frames": 10,
                "gemini_status": "completed",
                "gemini_summary": "Done once",
                "final_objects": [],
                "final_persons": [],
                "timeline": [],
                "shot_candidates": [],
                "local_only": False,
            },
        )

    analyzer._run_job = fake_run  # type: ignore[method-assign]
    s1 = analyzer.start(camera_id=903, video_path=str(same_vid), use_gemini=True)
    assert s1["status"] in {"queued", "running"}
    started_evt.wait(timeout=1.0)

    # Simultaneous upload of the exact same video on another camera_id -> MUST BE BLOCKED!
    s2 = analyzer.start(camera_id=904, video_path=str(same_vid), use_gemini=True)
    assert s2["status"] == "duplicate_blocked"
    assert s2["gemini_requests_made"] == 0

    gate.set()
    time.sleep(0.15)
    assert run_calls == 1

    # Duplicate upload after completion -> reuses cache with 0 Gemini calls!
    s3 = analyzer.start(camera_id=905, video_path=str(same_vid), use_gemini=True)
    assert s3["status"] == "completed"
    assert s3["cached"] is True
    assert s3["gemini_requests_made"] == 0
    assert run_calls == 1

    # Clean up cache entry
    db = SessionLocal()
    try:
        db.query(DeepAnalysisCache).filter(DeepAnalysisCache.file_sha256 == sha).delete()
        db.commit()
    finally:
        db.close()


def test_parse_retry_delay_helper():
    assert parse_retry_delay_seconds(RuntimeError("Please retry in 7.5s.")) == 7.5
    assert parse_retry_delay_seconds(RuntimeError("retryDelay: '12s'")) == 12.0
    resp = SimpleNamespace(headers={"Retry-After": "9"})
    err = RuntimeError("429")
    err.response = resp  # type: ignore[attr-defined]
    assert parse_retry_delay_seconds(err) == 9.0
