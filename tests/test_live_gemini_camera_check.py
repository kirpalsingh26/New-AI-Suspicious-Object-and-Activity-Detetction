from __future__ import annotations

import json
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "backend"))

from app.core.config import config_manager, env_settings
from app.db.database import Base, SessionLocal, engine
from app.db.models import GeminiRequestLog, GeminiUsage
from app.events.verifier.gemini_verifier import GeminiVerifier
from app.services.gemini_gateway import GeminiGateway


class _FakeModels:
    def __init__(self, response_text: str | None = None, error: Exception | None = None):
        self._text = response_text
        self._error = error
        self.calls = 0

    def generate_content(self, model, contents, config):
        self.calls += 1
        if self._error is not None:
            raise self._error
        return SimpleNamespace(text=self._text)


class _FakeClient:
    def __init__(self, models):
        self.models = models


def _dummy_frames(n: int = 6) -> list[np.ndarray]:
    return [np.full((120, 160, 3), i * 25, dtype=np.uint8) for i in range(n)]


def _reset_usage():
    Base.metadata.create_all(bind=engine)
    db = SessionLocal()
    try:
        db.query(GeminiRequestLog).delete()
        db.query(GeminiUsage).delete()
        db.commit()
    finally:
        db.close()


def test_live_burst_returns_one_per_person_and_flags_disagreement(monkeypatch):
    _reset_usage()
    monkeypatch.setattr(env_settings, "gemini_api_key", "test-key-not-real")
    monkeypatch.setitem(config_manager._data["models"]["gemini_verifier"], "per_minute_call_limit", 10)
    monkeypatch.setitem(config_manager._data["models"]["gemini_verifier"], "daily_call_limit", 20)
    payload = {
        "persons": [
            {"weapon": "gun", "holder": "person #1", "action": "aiming", "reason": "dark L-shaped object in hand"},
            {"weapon": "none", "holder": "person #1", "action": "standing", "reason": "duplicate lower priority"},
            {"weapon": "none", "holder": "person #2", "action": "walking", "reason": "empty hands"},
        ],
        "summary": "Person #1 appears to hold a gun; person #2 unarmed.",
    }
    fake_models = _FakeModels(response_text=json.dumps(payload))
    gw = GeminiGateway(client_factory=lambda _k, _t: _FakeClient(fake_models))
    verifier = GeminiVerifier(gateway=gw)

    res = verifier.check_live_burst(
        frames=_dummy_frames(6),
        local_persons=[
            {"track_id": 1, "local_weapon": "none", "activity": "standing"},
            {"track_id": 2, "local_weapon": "none", "activity": "walking"},
        ],
        trigger_reason="person appeared",
        cooldown_key="test_live_1",
        cooldown_seconds=10,
    )

    assert res["status"] == "completed"
    assert fake_models.calls == 1
    assert 2 <= res["frames_sent"] <= 6
    assert len(res["persons"]) == 2
    p1 = next(p for p in res["persons"] if p["holder"] == "person #1")
    p2 = next(p for p in res["persons"] if p["holder"] == "person #2")
    assert p1["weapon"] == "gun"
    assert p1["disagreement"] is True
    assert p2["weapon"] == "none"
    assert p2["disagreement"] is False
    assert res["disagreements_count"] == 1
    assert res["calls_used"] == 1
    assert res["remaining_calls"] == res["daily_limit"] - 1


def test_live_burst_enforces_cooldown_and_daily_limit(monkeypatch):
    _reset_usage()
    monkeypatch.setattr(env_settings, "gemini_api_key", "test-key-not-real")
    monkeypatch.setitem(config_manager._data["models"]["gemini_verifier"], "per_minute_call_limit", 10)
    monkeypatch.setitem(config_manager._data["models"]["gemini_verifier"], "daily_call_limit", 1)

    payload = {"persons": [], "summary": "empty"}
    fake_models = _FakeModels(response_text=json.dumps(payload))
    gw = GeminiGateway(client_factory=lambda _k, _t: _FakeClient(fake_models))
    verifier = GeminiVerifier(gateway=gw)

    first = verifier.check_live_burst(
        frames=_dummy_frames(4),
        local_persons=[],
        cooldown_key="cd_key",
        cooldown_seconds=60,
    )
    assert first["status"] == "completed"

    second = verifier.check_live_burst(
        frames=_dummy_frames(4),
        local_persons=[],
        cooldown_key="cd_key",
        cooldown_seconds=60,
    )
    assert second["status"] == "cooldown"
    assert fake_models.calls == 1

    third = verifier.check_live_burst(
        frames=_dummy_frames(4),
        local_persons=[],
        cooldown_key="another_key",
        cooldown_seconds=0,
    )
    assert third["status"] == "unavailable"
    assert third["display"] == "AI unavailable"
    assert third["remaining_calls"] == 0
    assert fake_models.calls == 1


def test_live_burst_returns_ai_unavailable_on_errors_and_missing_key(monkeypatch):
    _reset_usage()
    monkeypatch.setattr(env_settings, "gemini_api_key", "")
    verifier = GeminiVerifier(gateway=GeminiGateway())

    no_key = verifier.check_live_burst(frames=_dummy_frames(3), local_persons=[], cooldown_key="nokey")
    assert no_key["status"] == "unavailable"
    assert no_key["display"] == "AI unavailable"

    monkeypatch.setattr(env_settings, "gemini_api_key", "test-key-not-real")
    monkeypatch.setitem(config_manager._data["models"]["gemini_verifier"], "per_minute_call_limit", 10)
    monkeypatch.setitem(config_manager._data["models"]["gemini_verifier"], "daily_call_limit", 20)
    err_models = _FakeModels(error=RuntimeError("429 RESOURCE_EXHAUSTED quota exceeded"))
    verifier2 = GeminiVerifier(gateway=GeminiGateway(client_factory=lambda _k, _t: _FakeClient(err_models)))

    err_res = verifier2.check_live_burst(frames=_dummy_frames(3), local_persons=[], cooldown_key="errkey")
    assert err_res["status"] == "unavailable"
    assert err_res["display"] == "AI unavailable"
    assert "rate limit" in err_res["reason"].lower() or "429" in err_res["reason"].lower()
