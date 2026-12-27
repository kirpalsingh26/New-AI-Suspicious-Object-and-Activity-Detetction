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
