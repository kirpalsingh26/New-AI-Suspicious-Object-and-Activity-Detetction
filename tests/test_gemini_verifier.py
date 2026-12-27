from __future__ import annotations

import json
import os
from types import SimpleNamespace

import numpy as np
import pytest

from app.core.config import config_manager, env_settings
from app.events.verifier.gemini_verifier import (
    GeminiVerifier,
    _sample_key_frames,
    build_verification_prompt,
)


class _FakeModels:
    def __init__(self, response_text: str | None = None, exc: Exception | None = None):
        self.response_text = response_text
        self.exc = exc
        self.calls: list[dict] = []

    def generate_content(self, **kwargs):
        self.calls.append(kwargs)
        if self.exc is not None:
            raise self.exc
        return SimpleNamespace(text=self.response_text)


class _FakeClient:
    def __init__(self, models: _FakeModels):
        self.models = models


def _frames(n: int = 12) -> list[np.ndarray]:
    return [np.full((120, 160, 3), (i * 12) % 256, dtype=np.uint8) for i in range(n)]


def test_disabled_by_default_and_prompt_is_privacy_safe():
    assert config_manager.get("models.gemini_verifier.enabled") is False
    v = GeminiVerifier()
    res = v.verify_frames("intrusion", "Zone Intrusion", _frames(6))
    assert res["verdict"] == "unavailable"
    assert res["display"] == "AI review unavailable"

    prompt = build_verification_prompt("possible_robbery", "Possible Robbery", 6).lower()
    assert "do not identify" in prompt
    assert "do not infer emotion" in prompt
    assert "intent" in prompt


def test_sample_key_frames_bounds_to_4_to_8():
    assert len(_sample_key_frames(_frames(20), 6)) == 6
    assert len(_sample_key_frames(_frames(20), 20)) == 8
    assert len(_sample_key_frames(_frames(20), 1)) == 4
    assert len(_sample_key_frames(_frames(3), 6)) == 3


def test_confirmed_and_rejected_disagreement_and_missing_key(monkeypatch):
    monkeypatch.setattr(env_settings, "gemini_api_key", "")
    v_nokey = GeminiVerifier()
    r0 = v_nokey.verify_frames("intrusion", "Zone Intrusion", _frames(6), force=True)
    assert r0["verdict"] == "unavailable"
    assert r0["display"] == "AI review unavailable"

    monkeypatch.setattr(env_settings, "gemini_api_key", "fake-test-key")
    monkeypatch.setattr(
        config_manager,
        "get",
        lambda key, default=None: {
            "enabled": True,
            "model": "gemini-3.8-flash",
            "max_frames": 6,
            "daily_call_limit": 2,
            "per_event_cooldown_seconds": 30,
            "timeout_seconds": 10,
            "blur_faces_before_upload": False,
        }
        if key == "models.gemini_verifier"
        else default,
    )

    confirmed_json = json.dumps({
        "verdict": "confirmed",
        "description": "A person steps across the marked boundary.",
        "visible_objects": ["person"],
        "reason": "Visible person inside the zone across sequential frames.",
    })
    fake_models = _FakeModels(response_text=confirmed_json)
    verifier = GeminiVerifier(client_factory=lambda _k, _t: _FakeClient(fake_models))

    r1 = verifier.verify_frames("intrusion", "Zone Intrusion", _frames(10), cooldown_key="cam1:intrusion")
    assert r1["status"] == "completed"
    assert r1["verdict"] == "confirmed"
    assert r1["disagreement"] is False
    assert r1["frames_sent"] == 6
    assert r1["visible_objects"] == ["person"]
    assert fake_models.calls[0]["model"] == "gemini-3.8-flash"

    # Per-event cooldown blocks immediate second call for same key
    r_cd = verifier.verify_frames("intrusion", "Zone Intrusion", _frames(6), cooldown_key="cam1:intrusion")
    assert r_cd["verdict"] == "unavailable"
    assert "cooldown" in r_cd["reason"].lower()

    # Different key succeeds and flags disagreement when rejected
    fake_models.response_text = json.dumps({
        "verdict": "rejected",
        "description": "Person is holding a smartphone, not a weapon.",
        "visible_objects": ["person", "phone"],
        "reason": "Object is a phone rather than a weapon.",
    })
    r2 = verifier.verify_frames("weapon_held", "Possible Weapon", _frames(5), cooldown_key="cam1:weapon")
    assert r2["verdict"] == "rejected"
    assert r2["disagreement"] is True

    # Daily call limit (2/day) blocks 3rd call
    r_lim = verifier.verify_frames("fall", "Possible Fall", _frames(5), cooldown_key="cam1:fall")
    assert r_lim["verdict"] == "unavailable"
    assert "limit" in r_lim["reason"].lower()


@pytest.mark.parametrize(
    "response_text,exc,expected_sub",
    [
        ("{not valid json", None, "invalid structured"),
        (json.dumps({"verdict": "maybe", "description": "x", "visible_objects": [], "reason": "y"}), None, "invalid structured"),
        (None, RuntimeError("HTTP 429 rate limit exceeded"), "rate limit"),
        (None, TimeoutError("request timed out"), "timed out"),
        (None, ConnectionError("network unreachable"), "internet"),
    ],
)
def test_failure_modes_return_unavailable(monkeypatch, response_text, exc, expected_sub):
    monkeypatch.setattr(env_settings, "gemini_api_key", "fake-test-key")
    monkeypatch.setattr(
        config_manager,
        "get",
        lambda key, default=None: {
            "enabled": True,
            "model": "gemini-3.8-flash",
            "max_frames": 4,
            "daily_call_limit": 10,
            "per_event_cooldown_seconds": 0,
            "timeout_seconds": 5,
            "blur_faces_before_upload": False,
        }
        if key == "models.gemini_verifier"
        else default,
    )
    v = GeminiVerifier(client_factory=lambda _k, _t: _FakeClient(_FakeModels(response_text, exc)))
    res = v.verify_frames("intrusion", "Zone Intrusion", _frames(4))
    assert res["status"] == "unavailable"
    assert res["verdict"] == "unavailable"
    assert res["display"] == "AI review unavailable"
    assert expected_sub in res["reason"].lower()


@pytest.mark.skipif(not os.getenv("GEMINI_API_KEY"), reason="GEMINI_API_KEY not set; skipping real API smoke test")
def test_real_gemini_smoke_call():
    v = GeminiVerifier()
    res = v.verify_frames("intrusion", "Zone Intrusion", _frames(4), force=True)
    assert res["status"] in {"completed", "unavailable"}
    if res["status"] == "completed":
        assert res["verdict"] in {"confirmed", "rejected", "uncertain"}
