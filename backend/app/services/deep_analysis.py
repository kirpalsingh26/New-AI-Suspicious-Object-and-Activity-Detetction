"""4-pass offline Deep Analysis for uploaded videos.

Accuracy over speed; leaves live webcam/RTSP mode completely untouched.
Never saves any image files to disk (evidence frames stay in memory as base64 JPEG URLs).
Never hard-codes results for any specific video.
"""
from __future__ import annotations

import base64
import hashlib
import logging
import math
import threading
import time
import uuid
from collections import Counter, defaultdict, deque
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from pydantic import BaseModel, Field

from app.core.config import config_manager, env_settings
from app.db.database import SessionLocal
from app.db.models import DeepAnalysisCache
from app.events.verifier.gemini_verifier import _blur_faces
from app.services.gemini_gateway import gemini_gateway
from app.vision.actions.shot_detector import detect_shots
from app.vision.track.bytetrack_tracker import ByteTrackTracker

logger = logging.getLogger(__name__)


class DeepGeminiEvent(BaseModel):
    time_s: float = Field(description="Approximate timestamp in seconds where this happens.")
    object: str = Field(description="Concrete visible object involved (e.g., handgun, knife, phone, none, uncertain).")
    action: str = Field(description="Visible action (e.g., holding, loading, aiming, shot/muzzle flash, smoke, waving, phone use, fighting, uncertain, none).")
    confidence: float = Field(ge=0.0, le=1.0, description="Confidence 0.0-1.0 based strictly on visible frames.")
    evidence_note: str = Field(description="Short factual observation citing the visible frames.")


class DeepGeminiObject(BaseModel):
    object_label: str = Field(description="Single best object label (e.g., handgun, long_gun, knife, cell phone, bat, none, uncertain).")
    confidence: float = Field(ge=0.0, le=1.0)
    note: str = Field(description="Why this object matches the frames; say 'uncertain' if blurry/occluded.")


class DeepGeminiReviewSchema(BaseModel):
    summary: str = Field(description="Objective summary of what visibly happens across the video frames.")
    held_objects: list[DeepGeminiObject] = Field(default_factory=list)
    events: list[DeepGeminiEvent] = Field(default_factory=list)
    shots_seen_times_s: list[float] = Field(
        default_factory=list,
        description="Timestamps where a visible gunshot flash, recoil, or smoke puff actually occurs (empty list if none).",
    )


def _encode_data_url(frame: np.ndarray, max_dim: int = 960, quality: int = 84) -> str:
    h, w = frame.shape[:2]
    scale = min(1.0, max_dim / max(1, max(h, w)))
    img = cv2.resize(frame, (int(w * scale), int(h * scale))) if scale < 1.0 else frame
    ok, buf = cv2.imencode(".jpg", img, [int(cv2.IMWRITE_JPEG_QUALITY), quality])
    if not ok:
        return ""
    return "data:image/jpeg;base64," + base64.b64encode(buf.tobytes()).decode("ascii")


def _encode_jpeg_bytes(frame: np.ndarray, max_dim: int = 960, quality: int = 82) -> bytes | None:
    h, w = frame.shape[:2]
    scale = min(1.0, max_dim / max(1, max(h, w)))
    img = cv2.resize(frame, (int(w * scale), int(h * scale))) if scale < 1.0 else frame
    ok, buf = cv2.imencode(".jpg", img, [int(cv2.IMWRITE_JPEG_QUALITY), quality])
    return buf.tobytes() if ok else None


def _is_firearm_label(label: str) -> bool:
    low = (label or "").strip().lower()
    return any(tok in low for tok in ("gun", "handgun", "pistol", "rifle", "shotgun", "firearm", "revolver"))


def _canonical_group(label: str) -> str:
    low = (label or "").strip().lower()
    if _is_firearm_label(low):
        return "firearm"
    if any(tok in low for tok in ("knife", "blade", "dagger", "sword", "machete")):
        return "knife"
    if "scissor" in low:
        return "scissors"
    if any(tok in low for tok in ("bat", "club")):
        return "bat"
    if any(tok in low for tok in ("stick", "rod")):
        return "stick_rod"
    if "axe" in low:
        return "axe"
    if any(tok in low for tok in ("phone", "mobile", "smartphone")):
        return "cell phone"
    if "remote" in low:
        return "remote"
    if low in {"none", "nothing", ""}:
        return "none"
    if "uncertain" in low:
        return "uncertain"
    return low


def build_blind_gemini_prompt(overview_times: list[float], bursts: list[dict[str, Any]]) -> str:
    lines = [
        "You are an independent forensic video analyst reviewing frames from an uploaded video.",
        "You are NOT given any local model predictions — judge strictly from the visible frames below.",
        "",
        "Strict rules:",
        "- Do NOT identify any person, name individuals, or guess demographics (age, gender, race).",
        "- Do NOT infer emotion or criminal intent from appearance.",
        "- If an object or action is blurry, occluded, or ambiguous, report 'uncertain' — never guess or invent events.",
        "- Look closely at what is held in hands (distinguish handgun/pistol, long gun/rifle, knife, phone, remote, empty hand).",
        "- Check bursts carefully for gunfire signs: sudden muzzle flash, smoke puff, slide recoil, brass/bright burst.",
        "- List ONLY events you actually see in the frames.",
        "",
        f"Overview frames timestamps (s): {[round(t, 2) for t in overview_times]}",
    ]
    for b in bursts:
        lines.append(f"Burst '{b['reason']}' timestamps (s): {[round(f['time_s'], 2) for f in b['frames']]}")
    lines.append("\nReturn strictly valid JSON matching the requested schema.")
    return "\n".join(lines)


def _select_key_moments(
    frame_records: list[dict[str, Any]],
    shot_candidates: list[dict[str, Any]],
    fps: float,
    max_bursts: int = 5,
) -> list[dict[str, Any]]:
    """Select key moments across the whole video (weapon appears, flash/smoke jumps, fast hand motion, label changes)."""
    if not frame_records:
        return []
    moments: list[tuple[int, int, str]] = []  # (priority, frame_idx, reason)

    # 1. Brightness jump/hold flash candidates from shot_detector.py (highest priority)
    for sc in sorted(shot_candidates, key=lambda x: float(x.get("jump", 0.0)), reverse=True)[:3]:
        moments.append((100, int(sc["frame"]), f"flash_smoke_jump@{sc['time_s']}s"))

    # 2. First strong weapon frame + peak weapon frame
    wp_frames = [r for r in frame_records if r["raw_weapons"]]
    if wp_frames:
        first_w = wp_frames[0]
        peak_w = max(wp_frames, key=lambda r: max(w["confidence"] for w in r["raw_weapons"]))
        moments.append((95, first_w["frame_idx"], f"weapon_first@{first_w['time_s']:.2f}s"))
        if abs(peak_w["frame_idx"] - first_w["frame_idx"]) > max(3, int(fps * 0.5)):
            moments.append((92, peak_w["frame_idx"], f"weapon_peak@{peak_w['time_s']:.2f}s"))

    # 3. Object label change (e.g., cell phone <-> weapon)
    prev_labels: set[str] | None = None
    for r in frame_records:
        cur = set(r["object_labels"])
        if prev_labels is not None and cur != prev_labels:
            if any(_is_firearm_label(x) or "cell phone" in x or "knife" in x for x in (cur ^ prev_labels)):
                moments.append((80, r["frame_idx"], f"object_change@{r['time_s']:.2f}s"))
        prev_labels = cur

    # 4. Fast hand motion spike
    if frame_records:
        fastest = max(frame_records, key=lambda r: float(r["hand_speed"]))
        if fastest["hand_speed"] > 1.5:
            moments.append((70, fastest["frame_idx"], f"fast_hand@{fastest['time_s']:.2f}s"))

    # Deduplicate moments within 0.6s window keeping highest priority
    min_gap = max(4, int(fps * 0.6))
    selected: list[tuple[int, str]] = []
    for _prio, fidx, reason in sorted(moments, key=lambda x: (-x[0], x[1])):
        if any(abs(fidx - sf) < min_gap for sf, _ in selected):
            continue
        selected.append((fidx, reason))
        if len(selected) >= max_bursts:
            break
    selected.sort(key=lambda x: x[0])
    return [{"frame_idx": fi, "reason": rsn} for fi, rsn in selected]


def _run_blind_gemini(
    overview: list[dict[str, Any]],
    bursts: list[dict[str, Any]],
    use_gemini: bool,
    gemini_verifier: Any = None,
    reference_examples: list[dict[str, Any]] | None = None,
    job_id: str | None = None,
    max_requests: int = 2,
) -> dict[str, Any]:
    cfg = config_manager.get("models.gemini_verifier", {}) or {}
    model_id = str(cfg.get("model", "gemini-3.8-flash"))
    timeout_s = max(45, int(cfg.get("timeout_seconds", 30)))
    blur_before = bool(cfg.get("blur_faces_before_upload", True))

    if not use_gemini:
        return {
            "status": "skipped",
            "display": "Local models only (Gemini turned off)",
            "local_only": True,
            "model": model_id,
            "parsed": None,
            "requests_made": 0,
        }

    # Resolve gateway from passed verifier if present (for isolated unit test mocking), else singleton
    gw = getattr(gemini_verifier, "gateway", None) if gemini_verifier is not None else None
    if gw is None:
        gw = gemini_gateway

    # Support legacy mocked verifier objects exposing only reserve_call()
    if gemini_verifier is not None and not hasattr(gemini_verifier, "gateway") and hasattr(gemini_verifier, "reserve_call"):
        allowed, used, limit = gemini_verifier.reserve_call()
        if not allowed:
            return {
                "status": "over_limit",
                "display": f"Local models only (Gemini daily limit reached: {used}/{limit})",
                "local_only": True,
                "model": model_id,
                "parsed": None,
                "requests_made": 0,
            }

    from google.genai import types

    prompt = build_blind_gemini_prompt([o["time_s"] for o in overview], bursts)
    if reference_examples:
        ref_lines = ["", "Approved reference examples from Model Trainer memory:"]
        for ex in reference_examples[:4]:
            ref_lines.append(f"- Label: {ex.get('label', 'unknown')} | Note: {ex.get('description', '')[:160]}")
        prompt = prompt + "\n" + "\n".join(ref_lines)

    contents: list[Any] = [prompt]
    if reference_examples:
        for ex in reference_examples[:4]:
            rb = ex.get("image_bytes")
            if rb:
                contents.append(f"[Reference example: {ex.get('label', 'unknown')}]")
                contents.append(types.Part.from_bytes(data=rb, mime_type="image/jpeg"))
    for o in overview:
        img = _blur_faces(o["frame"]) if blur_before else o["frame"]
        jb = _encode_jpeg_bytes(img, max_dim=768, quality=78)
        if jb:
            contents.append(f"[Overview t={o['time_s']:.2f}s]")
            contents.append(types.Part.from_bytes(data=jb, mime_type="image/jpeg"))
    for b in bursts:
        contents.append(f"[Key-moment burst: {b['reason']}]")
        for f in b["frames"]:
            img = _blur_faces(f["frame"]) if blur_before else f["frame"]
            jb = _encode_jpeg_bytes(img, max_dim=960, quality=82)
            if jb:
                contents.append(f"[t={f['time_s']:.2f}s]")
                contents.append(types.Part.from_bytes(data=jb, mime_type="image/jpeg"))

    # STRICT CAP: at most 2 HTTP requests per video analysis, INCLUDING retries!
    req_cap = max(1, min(2, int(max_requests)))
    gw_res = gw.generate_json(
        purpose="deep_analysis",
        contents=contents,
        response_schema=DeepGeminiReviewSchema,
        model=model_id,
        temperature=0.1,
        timeout_seconds=timeout_s,
        job_id=job_id,
        max_requests=req_cap,
        allow_retry=(req_cap >= 2),
    )
    if not gw_res.ok:
        status_out = "over_limit" if gw_res.status in {"blocked_rpd", "daily_quota_exhausted"} else "unavailable"
        return {
            "status": status_out,
            "display": f"Local models only — {gw_res.reason}",
            "local_only": True,
            "model": model_id,
            "parsed": None,
            "requests_made": gw_res.attempts_made,
            "gateway_status": gw_res.status,
            "retry_after_s": gw_res.retry_after_s,
        }

    parsed = DeepGeminiReviewSchema.model_validate_json(gw_res.text)
    return {
        "status": "completed",
        "display": "completed",
        "local_only": False,
        "model": model_id,
        "parsed": parsed.model_dump(),
        "requests_made": gw_res.attempts_made,
        "total_tokens": gw_res.total_tokens,
    }


def fuse_final_answers(
    local_weapon_votes: dict[str, dict[str, Any]],
    shot_candidates: list[dict[str, Any]],
    gemini_result: dict[str, Any],
    burst_thumbs: dict[str, list[dict[str, Any]]],
    local_phone_seen: bool,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Pass 4: produce ONE final answer per object across the whole video and a grounded timeline.

    - Both agree -> 'confirmed'
    - Disagree or only one sees it -> 'needs review' showing both
    - Never invent a gunshot event unless a firearm is actually confirmed locally or by Gemini
    """
    gem_parsed = gemini_result.get("parsed") if gemini_result.get("status") == "completed" else None
    gem_objects = (gem_parsed or {}).get("held_objects") or []
    gem_events = (gem_parsed or {}).get("events") or []
    gem_shot_times = [float(t) for t in ((gem_parsed or {}).get("shots_seen_times_s") or [])]

    # Pick single winning local weapon label across the whole video (bidirectional vote)
    local_winner_label = "none"
    local_winner_conf = 0.0
    local_winner_holder: int | None = None
    if local_weapon_votes:
        best_cls, best_info = max(local_weapon_votes.items(), key=lambda kv: kv[1]["score_sum"])
        local_winner_label = best_cls
        local_winner_conf = round(float(best_info["max_conf"]), 3)
        local_winner_holder = best_info.get("holder_id")
    elif local_phone_seen:
        local_winner_label = "cell phone"
        local_winner_conf = 0.0

    # Pick single winning Gemini held object
    gem_winner_label = "none"
    gem_winner_conf = 0.0
    gem_winner_note = ""
    if gem_objects:
        best_g = max(gem_objects, key=lambda o: float(o.get("confidence", 0.0)))
        gem_winner_label = str(best_g.get("object_label") or "uncertain")
        gem_winner_conf = round(float(best_g.get("confidence", 0.0)), 3)
        gem_winner_note = str(best_g.get("note") or "")

    lg = _canonical_group(local_winner_label)
    gg = _canonical_group(gem_winner_label)
    final_objects: list[dict[str, Any]] = []
    timeline: list[dict[str, Any]] = []

    has_any_object = (lg not in {"none", ""}) or (gg not in {"none", ""})
    if has_any_object:
        if gem_parsed is None:
            status = "needs review"
            final_label = local_winner_label if lg not in {"none", ""} else "uncertain"
            final_conf = local_winner_conf
            reason = f"Local model only ({gemini_result.get('display', 'Gemini unavailable')})."
        elif lg == gg and lg not in {"none", "uncertain"}:
            status = "confirmed"
            final_label = gem_winner_label if _is_firearm_label(gem_winner_label) else local_winner_label
            final_conf = round(max(local_winner_conf, gem_winner_conf), 3)
            reason = f"Local and Gemini agree: {final_label}."
        elif lg == "none" and gg not in {"none", "uncertain"}:
            status = "needs review"
            final_label = gem_winner_label
            final_conf = gem_winner_conf
            reason = f"Local missed object; Gemini saw '{gem_winner_label}' ({gem_winner_conf:.0%})."
        elif gg == "none" and lg not in {"none", "uncertain"}:
            status = "needs review"
            final_label = local_winner_label
            final_conf = local_winner_conf
            reason = f"Local saw '{local_winner_label}' ({local_winner_conf:.0%}); Gemini saw none."
        else:
            status = "needs review"
            # Never show 'cell phone' when Gemini flags a weapon or either is uncertain
            final_label = gem_winner_label if _is_firearm_label(gem_winner_label) else (
                local_winner_label if _is_firearm_label(local_winner_label) else "uncertain - review"
            )
            final_conf = round(max(local_winner_conf, gem_winner_conf), 3)
            reason = f"Disagreement — Local: '{local_winner_label}' vs Gemini: '{gem_winner_label}'."

        first_thumbs = next(iter(burst_thumbs.values()), []) if burst_thumbs else []
        final_objects.append({
            "object_id": 1,
            "final_label": final_label,
            "holder_id": local_winner_holder,
            "confidence": final_conf,
            "status": status,
            "local_label": local_winner_label,
            "local_confidence": local_winner_conf,
            "gemini_label": gem_winner_label if gem_parsed is not None else "unavailable",
            "gemini_confidence": gem_winner_conf if gem_parsed is not None else None,
            "reason": reason,
            "gemini_note": gem_winner_note,
        })
        timeline.append({
            "time_s": 0.0,
            "object": final_label,
            "action": "object present",
            "confidence": final_conf,
            "status": status,
            "local_label": local_winner_label,
            "gemini_label": gem_winner_label if gem_parsed is not None else "unavailable",
            "reason": reason,
            "evidence_frames": first_thumbs[:4],
        })

    # Gunshot check: ONLY promote shot_detector brightness jumps when a firearm is present!
    gun_confirmed_anywhere = _is_firearm_label(local_winner_label) or _is_firearm_label(gem_winner_label)
    if gun_confirmed_anywhere:
        for sc in shot_candidates:
            st = float(sc["time_s"])
            gem_agrees = any(abs(gt - st) <= 0.6 for gt in gem_shot_times)
            b_key = f"flash_smoke_jump@{sc['time_s']}s"
            timeline.append({
                "time_s": st,
                "object": final_objects[0]["final_label"] if final_objects else "firearm",
                "action": "possible shot / muzzle flash",
                "confidence": 0.85 if gem_agrees else min(0.75, round(0.45 + float(sc.get("jump", 0.0)) / 40.0, 2)),
                "status": "confirmed" if gem_agrees else "needs review",
                "local_label": f"flash/smoke jump (+{sc.get('jump', 0.0)})",
                "gemini_label": "shot/flash seen" if gem_agrees else ("not confirmed" if gem_parsed else "unavailable"),
                "reason": (
                    f"shot_detector brightness jump (+{sc.get('jump')}) AND Gemini confirmed flash/shot."
                    if gem_agrees
                    else f"shot_detector brightness jump (+{sc.get('jump')}) with firearm in video — review frames."
                ),
                "evidence_frames": burst_thumbs.get(b_key, [])[:5],
            })

    # Include any extra distinct Gemini events (e.g., loading, aiming, waving)
    for ge in gem_events:
        gt = float(ge.get("time_s", 0.0))
        act = str(ge.get("action") or "uncertain")
        if act.lower() in {"none", "nothing"}:
            continue
        if "shot" in act.lower() or "flash" in act.lower():
            if any(abs(t["time_s"] - gt) <= 0.6 and "shot" in t["action"] for t in timeline):
                continue
        timeline.append({
            "time_s": round(gt, 2),
            "object": str(ge.get("object") or "uncertain"),
            "action": act,
            "confidence": round(float(ge.get("confidence", 0.0)), 3),
            "status": "needs review",
            "local_label": "—",
            "gemini_label": act,
            "reason": str(ge.get("evidence_note") or "Gemini independent observation"),
            "evidence_frames": [],
        })

    timeline.sort(key=lambda r: float(r["time_s"]))
    return final_objects, timeline


def compute_file_sha256(file_path: str | Path) -> str:
    """Compute SHA-256 hex digest of a video file in chunks."""
    h = hashlib.sha256()
    with Path(file_path).open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def build_final_persons(
    person_weapon_votes: dict[int, dict[str, dict[str, Any]]],
    person_frames_seen: dict[int, int],
    final_objects: list[dict[str, Any]],
    gemini_result: dict[str, Any],
) -> list[dict[str, Any]]:
    """Return strictly ONE final label per detected person; 'needs review' whenever unsure."""
    gem_done = gemini_result.get("status") == "completed"
    gem_obj = final_objects[0] if final_objects else None
    results: list[dict[str, Any]] = []

    person_ids = sorted(set(person_frames_seen.keys()) | set(person_weapon_votes.keys()))
    for pid in person_ids:
        votes = person_weapon_votes.get(pid) or {}
        if votes:
            best_cls, info = max(votes.items(), key=lambda kv: kv[1]["score_sum"])
            local_label = best_cls
            local_conf = round(float(info["max_conf"]), 3)
            hits = int(info["hits"])
        else:
            local_label = "none"
            local_conf = 0.0
            hits = 0

        lg = _canonical_group(local_label)
        if gem_obj and (gem_obj.get("holder_id") == pid or len(person_ids) == 1):
            gem_label = str(gem_obj.get("gemini_label") or "unavailable")
            gg = _canonical_group(gem_label)
            if not gem_done:
                status = "needs review" if lg not in {"none", ""} else "confirmed"
                final_label = local_label if lg not in {"none", ""} else "none"
                reason = f"Local only ({gemini_result.get('display', 'Gemini unavailable')})."
            elif lg == gg and lg not in {"uncertain"}:
                status = "confirmed"
                final_label = str(gem_obj.get("final_label") or local_label) if lg != "none" else "none"
                reason = f"Local and Gemini agree: {final_label}."
            else:
                status = "needs review"
                final_label = str(gem_obj.get("final_label") or "uncertain")
                reason = f"Disagreement or unsure — Local: '{local_label}' vs Gemini: '{gem_label}'."
        else:
            if lg in {"none", ""}:
                status = "confirmed" if gem_done else "needs review"
                final_label = "none"
                reason = (
                    "No weapon detected locally or flagged for this person."
                    if gem_done
                    else f"No local weapon; {gemini_result.get('display', 'Gemini unavailable')}."
                )
            else:
                status = "needs review"
                final_label = local_label
                reason = f"Local weapon vote '{local_label}' ({hits} hits, max {local_conf:.0%}); review required."

        results.append({
            "person_id": pid,
            "frames_seen": int(person_frames_seen.get(pid, 0)),
            "final_label": final_label,
            "confidence": local_conf if final_label == local_label else float((gem_obj or {}).get("confidence", local_conf)),
            "status": status,
            "local_label": local_label,
            "gemini_label": str((gem_obj or {}).get("gemini_label", "unavailable")) if (gem_done and len(person_ids) == 1) else ("unavailable" if not gem_done else "none"),
            "reason": reason,
        })
    return results


class DeepVideoAnalyzer:
    """Manages queued, cancellable, cached 4-pass Deep Analysis jobs (in-memory thumbnails, zero saved images)."""

    def __init__(self, pipeline_manager: Any) -> None:
        self.pm = pipeline_manager
        self._lock = threading.Lock()
        self._jobs: dict[int, dict[str, Any]] = {}
        self._cancel_events: dict[int, threading.Event] = {}
        self._queue: deque[tuple[int, str, str, bool, str]] = deque()  # (cam_id, job_id, video_path, use_gemini, sha256)
        self._active_sha256: dict[str, tuple[int, str]] = {}  # sha256 -> (cam_id, job_id) blocks simultaneous duplicate uploads
        self._worker_running = False

    def _queue_snapshot_locked(self) -> list[int]:
        return [item[0] for item in self._queue]

    def _sync_queue_positions_locked(self) -> None:
        qlen = len(self._queue)
        for pos, (cid, jid, *_rest) in enumerate(self._queue, start=1):
            job = self._jobs.get(cid)
            if job and job.get("job_id") == jid and job.get("status") == "queued":
                job["queue_position"] = pos
                job["queue_length"] = qlen

    def get_queue_status(self) -> dict[str, Any]:
        with self._lock:
            self._sync_queue_positions_locked()
            items = [
                {
                    "camera_id": cid,
                    "job_id": jid,
                    "queue_position": pos,
                    "status": (self._jobs.get(cid) or {}).get("status", "queued"),
                }
                for pos, (cid, jid, *_rest) in enumerate(self._queue, start=1)
            ]
            running = [
                {"camera_id": cid, "job_id": j.get("job_id"), "progress_pct": j.get("progress_pct", 0), "stage": j.get("stage", "")}
                for cid, j in self._jobs.items()
                if j.get("status") == "running"
            ]
            return {"running": running, "queued": items, "queue_length": len(items)}

    def _lookup_cache(self, file_sha256: str) -> dict[str, Any] | None:
        try:
            db = SessionLocal()
            try:
                row = db.query(DeepAnalysisCache).filter(DeepAnalysisCache.file_sha256 == file_sha256).first()
                if not row:
                    return None
                res = dict(row.result_json or {})
                res["job_id"] = row.job_id
                res["total_frames"] = row.total_frames
                res["gemini_status"] = row.gemini_status
                res["gemini_summary"] = row.gemini_summary
                res["cached"] = True
                res["file_sha256"] = file_sha256
                res["completed_at"] = row.created_at.isoformat() if row.created_at else None
                return res
            finally:
                db.close()
        except Exception:
            return None

    def _save_cache(self, file_sha256: str, job_state: dict[str, Any]) -> None:
        if not file_sha256:
            return
        try:
            text_timeline = [
                {k: v for k, v in row.items() if k != "evidence_frames"}
                for row in (job_state.get("timeline") or [])
            ]
            payload = {
                "final_objects": job_state.get("final_objects") or [],
                "final_persons": job_state.get("final_persons") or [],
                "timeline": text_timeline,
                "shot_candidates": job_state.get("shot_candidates") or [],
                "local_only": bool(job_state.get("local_only", False)),
            }
            db = SessionLocal()
            try:
                row = db.query(DeepAnalysisCache).filter(DeepAnalysisCache.file_sha256 == file_sha256).first()
                if row:
                    row.job_id = str(job_state.get("job_id") or "")
                    row.total_frames = int(job_state.get("total_frames") or 0)
                    row.gemini_status = str(job_state.get("gemini_status") or "unavailable")
                    row.gemini_summary = job_state.get("gemini_summary")
                    row.result_json = payload
                else:
                    db.add(
                        DeepAnalysisCache(
                            file_sha256=file_sha256,
                            job_id=str(job_state.get("job_id") or ""),
                            total_frames=int(job_state.get("total_frames") or 0),
                            gemini_status=str(job_state.get("gemini_status") or "unavailable"),
                            gemini_summary=job_state.get("gemini_summary"),
                            result_json=payload,
                        )
                    )
                db.commit()
            finally:
                db.close()
        except Exception:
            logger.exception("Failed caching Deep Analysis result for sha256=%s", file_sha256)

    def get_state(self, camera_id: int) -> dict[str, Any] | None:
        with self._lock:
            self._sync_queue_positions_locked()
            job = self._jobs.get(camera_id)
            return dict(job) if job else None

    def get_summary_for_report(self, camera_id: int) -> dict[str, Any] | None:
        """Text-only summary for the inline surveillance report (strips base64 image data)."""
        with self._lock:
            job = self._jobs.get(camera_id)
            if not job or job.get("status") != "completed":
                return None
            return {
                "job_id": job["job_id"],
                "completed_at": job["completed_at"],
                "total_frames": job["total_frames"],
                "final_objects": job["final_objects"],
                "final_persons": job.get("final_persons", []),
                "gemini_status": job["gemini_status"],
                "cached": bool(job.get("cached", False)),
                "local_only": bool(job.get("local_only", False)),
                "timeline": [
                    {k: v for k, v in row.items() if k != "evidence_frames"}
                    for row in job["timeline"]
                ],
            }

    def cancel(self, camera_id: int) -> dict[str, Any]:
        with self._lock:
            job = self._jobs.get(camera_id)
            if not job:
                return {"status": "idle", "camera_id": camera_id}
            # Remove from queue if still waiting
            self._queue = deque([item for item in self._queue if item[0] != camera_id])
            ev = self._cancel_events.get(camera_id)
            if ev is not None:
                ev.set()
            if job.get("status") in {"queued", "running"}:
                sha = str(job.get("file_sha256") or "")
                if sha and self._active_sha256.get(sha) == (camera_id, job.get("job_id")):
                    self._active_sha256.pop(sha, None)
                job["status"] = "cancelled"
                job["stage"] = "Cancelled by user"
                job["queue_position"] = 0
                job["completed_at"] = datetime.now(timezone.utc).isoformat()
            self._sync_queue_positions_locked()
            return dict(job)

    def start(self, camera_id: int, video_path: str, use_gemini: bool = True, force: bool = False) -> dict[str, Any]:
        vp = Path(video_path)
        # Validate file BEFORE queueing or making ANY Gemini calls
        if not vp.exists() or not vp.is_file() or vp.stat().st_size == 0:
            err_state: dict[str, Any] = {
                "job_id": f"DEEP-ERR-{uuid.uuid4().hex[:6].upper()}",
                "camera_id": camera_id,
                "status": "error",
                "pass_num": 0,
                "stage": "Invalid or empty video file",
                "progress_pct": 0,
                "current_frame": 0,
                "total_frames": 0,
                "final_objects": [],
                "final_persons": [],
                "timeline": [],
                "gemini_status": "skipped (invalid file)",
                "gemini_requests_made": 0,
                "local_only": True,
                "cached": False,
                "error": "Video file is missing, empty, or invalid.",
                "completed_at": datetime.now(timezone.utc).isoformat(),
            }
            with self._lock:
                self._jobs[camera_id] = err_state
            return dict(err_state)

        file_sha = ""
        try:
            file_sha = compute_file_sha256(vp)
        except Exception:
            file_sha = ""

        # Reuse saved results for the exact same file unless forced
        if not force and file_sha:
            cached = self._lookup_cache(file_sha)
            if cached is not None:
                state: dict[str, Any] = {
                    "job_id": cached["job_id"],
                    "camera_id": camera_id,
                    "status": "completed",
                    "pass_num": 4,
                    "stage": "Reused saved Deep Analysis result for this file",
                    "progress_pct": 100,
                    "current_frame": cached["total_frames"],
                    "total_frames": cached["total_frames"],
                    "final_objects": cached.get("final_objects") or [],
                    "final_persons": cached.get("final_persons") or [],
                    "timeline": cached.get("timeline") or [],
                    "shot_candidates": cached.get("shot_candidates") or [],
                    "gemini_status": cached.get("gemini_status") or "unavailable",
                    "gemini_summary": cached.get("gemini_summary"),
                    "gemini_requests_made": 0,
                    "local_only": bool(cached.get("local_only", False)),
                    "cached": True,
                    "file_sha256": file_sha,
                    "queue_position": 0,
                    "queue_length": 0,
                    "error": None,
                    "started_at": cached.get("completed_at"),
                    "completed_at": cached.get("completed_at"),
                }
                with self._lock:
                    self._jobs[camera_id] = state
                return dict(state)

        job_id = f"DEEP-{uuid.uuid4().hex[:8].upper()}"
        cancel_ev = threading.Event()
        with self._lock:
            # Block SIMULTANEOUS duplicate jobs for the exact same SHA-256 (even on another camera_id!)
            if file_sha and file_sha in self._active_sha256:
                dup_cam_id, dup_job_id = self._active_sha256[file_sha]
                dup_state = {
                    "job_id": dup_job_id,
                    "camera_id": camera_id,
                    "status": "duplicate_blocked",
                    "duplicate_of_camera_id": dup_cam_id,
                    "duplicate_of_job_id": dup_job_id,
                    "pass_num": 0,
                    "stage": f"Duplicate job blocked (already queued/running as {dup_job_id})",
                    "progress_pct": 0,
                    "current_frame": 0,
                    "total_frames": 0,
                    "final_objects": [],
                    "final_persons": [],
                    "timeline": [],
                    "gemini_status": "skipped (duplicate)",
                    "gemini_requests_made": 0,
                    "local_only": False,
                    "cached": False,
                    "file_sha256": file_sha,
                    "error": None,
                }
                self._jobs[camera_id] = dup_state
                return dict(dup_state)

            # Avoid duplicate queued/running entry for the same camera
            self._queue = deque([item for item in self._queue if item[0] != camera_id])
            prev_ev = self._cancel_events.get(camera_id)
            if prev_ev is not None:
                prev_ev.set()
            self._cancel_events[camera_id] = cancel_ev
            if file_sha:
                self._active_sha256[file_sha] = (camera_id, job_id)
            self._queue.append((camera_id, job_id, video_path, use_gemini, file_sha))
            pos = len(self._queue)
            state = {
                "job_id": job_id,
                "camera_id": camera_id,
                "status": "queued",
                "pass_num": 0,
                "stage": f"Queued (#{pos} in line)…",
                "progress_pct": 0,
                "current_frame": 0,
                "total_frames": 0,
                "final_objects": [],
                "final_persons": [],
                "timeline": [],
                "gemini_status": "pending",
                "local_only": False,
                "cached": False,
                "file_sha256": file_sha,
                "queue_position": pos,
                "queue_length": pos,
                "error": None,
                "started_at": datetime.now(timezone.utc).isoformat(),
                "completed_at": None,
            }
            self._jobs[camera_id] = state
            self._sync_queue_positions_locked()
            should_spawn = not self._worker_running
            if should_spawn:
                self._worker_running = True

        if should_spawn:
            threading.Thread(
                target=self._drain_queue,
                name="deep-analysis-queue",
                daemon=True,
            ).start()
        return dict(state)

    def _drain_queue(self) -> None:
        while True:
            with self._lock:
                if not self._queue:
                    self._worker_running = False
                    return
                cam_id, job_id, video_path, use_gemini, file_sha = self._queue.popleft()
                cancel_ev = self._cancel_events.get(cam_id)
                job = self._jobs.get(cam_id)
                if not job or job.get("job_id") != job_id or (cancel_ev and cancel_ev.is_set()):
                    self._sync_queue_positions_locked()
                    continue
                job["status"] = "running"
                job["pass_num"] = 1
                job["queue_position"] = 0
                job["stage"] = "Pass 1/4: Opening video…"
                self._sync_queue_positions_locked()
            self._run_job(cam_id, job_id, video_path, use_gemini, file_sha, cancel_ev)
            with self._lock:
                if file_sha and self._active_sha256.get(file_sha) == (cam_id, job_id):
                    self._active_sha256.pop(file_sha, None)

    def _update(self, camera_id: int, job_id: str, **fields: Any) -> None:
        with self._lock:
            job = self._jobs.get(camera_id)
            if job and job["job_id"] == job_id:
                job.update(fields)

    def _is_cancelled(self, cancel_ev: threading.Event | None) -> bool:
        return cancel_ev is not None and cancel_ev.is_set()

    def _run_job(
        self,
        camera_id: int,
        job_id: str,
        video_path: str,
        use_gemini: bool,
        file_sha: str = "",
        cancel_ev: threading.Event | None = None,
    ) -> None:
        try:
            if self._is_cancelled(cancel_ev):
                self._update(camera_id, job_id, status="cancelled", stage="Cancelled by user", completed_at=datetime.now(timezone.utc).isoformat())
                return
            vp = Path(video_path)
            if not vp.exists():
                self._update(camera_id, job_id, status="error", error=f"Video file not found: {vp}")
                return

            cap = cv2.VideoCapture(str(vp))
            if not cap.isOpened():
                self._update(camera_id, job_id, status="error", error=f"Cannot open video: {vp}")
                return

            fps = float(cap.get(cv2.CAP_PROP_FPS) or 30.0)
            total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
            self._update(camera_id, job_id, total_frames=total, stage="Pass 1/4: Analyzing every frame (no skipping)…")

            # PASS 1: EVERY FRAME (local, imgsz=960 + hand crops, pose, hands, shot_detector)
            tracker = ByteTrackTracker()
            frame_records: list[dict[str, Any]] = []
            local_weapon_votes: dict[str, dict[str, Any]] = {}
            person_weapon_votes: dict[int, dict[str, dict[str, Any]]] = defaultdict(dict)
            person_frames_seen: Counter[int] = Counter()
            local_phone_seen = False
            prev_wrists: dict[tuple[int, str], tuple[float, float]] = {}
            orig_imgsz = self.pm.weapons.imgsz
            self.pm.weapons.imgsz = 960
            self.pm.weapons.reset_camera(camera_id + 100000)

            idx = 0
            try:
                while True:
                    if self._is_cancelled(cancel_ev):
                        self._update(camera_id, job_id, status="cancelled", stage="Cancelled by user", completed_at=datetime.now(timezone.utc).isoformat())
                        return
                    ok, frame = cap.read()
                    if not ok:
                        break
                    ts = idx / max(1e-3, fps)
                    dets = self.pm.detector.detect(frame)
                    tracks = tracker.update(frame, dets, ts)
                    self.pm.pose.estimate(frame, tracks)
                    self.pm.hands.analyze(frame, tracks, dets)

                    for tr in tracks:
                        if tr.class_name == "person":
                            person_frames_seen[int(tr.track_id)] += 1

                    raw_ws: list[dict[str, Any]] = []
                    weapon_dets = self.pm.weapons.detect(frame, dets, tracks, camera_id=camera_id + 100000, raw_out=raw_ws)
                    holder_by_obj = {
                        wd.object_id: wd.linked_track_id
                        for wd in weapon_dets
                        if wd.object_id is not None
                    }

                    if any(d.class_name.lower() in {"cell phone", "remote"} for d in dets):
                        local_phone_seen = True

                    # Accumulate full-video weapon votes (bidirectional across earlier & later frames)
                    raw_summary = []
                    for w in raw_ws:
                        if isinstance(w, dict):
                            conf = float(w.get("confidence", 0.0))
                            cname = str(w.get("canonical_class") or w.get("class_name") or "unknown")
                            holder_id = holder_by_obj.get(w.get("object_id"))
                        else:
                            conf = float(w.confidence)
                            cname = str(w.class_name)
                            holder_id = w.linked_track_id
                        if conf < 0.20:
                            continue
                        raw_summary.append({"class_name": cname, "confidence": round(conf, 3), "holder_id": holder_id})
                        entry = local_weapon_votes.setdefault(cname, {"score_sum": 0.0, "max_conf": 0.0, "hits": 0, "holder_id": holder_id})
                        entry["score_sum"] += conf
                        entry["hits"] += 1
                        if conf > entry["max_conf"]:
                            entry["max_conf"] = conf
                            entry["holder_id"] = holder_id
                        if holder_id is not None:
                            p_entry = person_weapon_votes[int(holder_id)].setdefault(
                                cname, {"score_sum": 0.0, "max_conf": 0.0, "hits": 0}
                            )
                            p_entry["score_sum"] += conf
                            p_entry["hits"] += 1
                            if conf > p_entry["max_conf"]:
                                p_entry["max_conf"] = conf

                    # Compute max wrist speed for Pass 2 key-moment selection
                    max_hspd = 0.0
                    for tr in tracks:
                        if tr.class_name != "person":
                            continue
                        for h in tr.hands:
                            k = (tr.track_id, h.handedness)
                            if k in prev_wrists:
                                px, py = prev_wrists[k]
                                spd = (math.hypot(h.wrist_px[0] - px, h.wrist_px[1] - py) / max(1.0, tr.height_px)) * fps
                                max_hspd = max(max_hspd, spd)
                            prev_wrists[k] = h.wrist_px

                    obj_labels = sorted({d.class_name.lower() for d in dets} | {w["class_name"].lower() for w in raw_summary})
                    frame_records.append({
                        "frame_idx": idx,
                        "time_s": round(ts, 2),
                        "raw_weapons": raw_summary,
                        "object_labels": obj_labels,
                        "hand_speed": round(max_hspd, 2),
                    })
                    idx += 1
                    if idx % 10 == 0 or idx == total:
                        pct = int(55 * (idx / max(1, total)))
                        self._update(
                            camera_id, job_id,
                            current_frame=idx,
                            total_frames=max(total, idx),
                            progress_pct=min(55, pct),
                            stage=f"Pass 1/4: Local scan frame {idx}/{max(total, idx)} (imgsz=960)…",
                        )
            finally:
                cap.release()
                self.pm.weapons.imgsz = orig_imgsz
                self.pm.weapons.reset_camera(camera_id + 100000)

            if self._is_cancelled(cancel_ev):
                self._update(camera_id, job_id, status="cancelled", stage="Cancelled by user", completed_at=datetime.now(timezone.utc).isoformat())
                return

            shot_candidates = detect_shots(str(vp))

            # PASS 2: KEY MOMENTS & IN-MEMORY CONSECUTIVE FULL-RES BURSTS
            self._update(camera_id, job_id, pass_num=2, progress_pct=62, stage="Pass 2/4: Extracting key-moment bursts…")
            moments = _select_key_moments(frame_records, shot_candidates, fps=fps, max_bursts=5)
            overview_idxs = (
                sorted({int(x) for x in np.linspace(0, max(0, idx - 1), num=min(5, max(1, idx)))})
                if idx > 0 else []
            )
            wanted_burst_idxs: set[int] = set(overview_idxs)
            for m in moments:
                fi = m["frame_idx"]
                for off in range(-2, 4):
                    if 0 <= fi + off < idx:
                        wanted_burst_idxs.add(fi + off)

            grabbed: dict[int, np.ndarray] = {}
            cap2 = cv2.VideoCapture(str(vp))
            try:
                for target_fi in sorted(wanted_burst_idxs):
                    cap2.set(cv2.CAP_PROP_POS_FRAMES, target_fi)
                    ok, fr = cap2.read()
                    if ok and fr is not None:
                        grabbed[target_fi] = fr
            finally:
                cap2.release()

            overview = [{"frame_idx": fi, "time_s": round(fi / max(1e-3, fps), 2), "frame": grabbed[fi]} for fi in overview_idxs if fi in grabbed]
            bursts: list[dict[str, Any]] = []
            burst_thumbs: dict[str, list[dict[str, Any]]] = {}
            for m in moments:
                fi = m["frame_idx"]
                b_frames = []
                thumbs = []
                for off in range(-2, 4):
                    tfi = fi + off
                    if tfi in grabbed:
                        t_s = round(tfi / max(1e-3, fps), 2)
                        b_frames.append({"frame_idx": tfi, "time_s": t_s, "frame": grabbed[tfi]})
                        thumbs.append({"frame_idx": tfi, "time_s": t_s, "data_url": _encode_data_url(grabbed[tfi], max_dim=480, quality=72)})
                if b_frames:
                    bursts.append({"reason": m["reason"], "frames": b_frames})
                    burst_thumbs[m["reason"]] = thumbs

            if self._is_cancelled(cancel_ev):
                self._update(camera_id, job_id, status="cancelled", stage="Cancelled by user", completed_at=datetime.now(timezone.utc).isoformat())
                return

            # PASS 3: INDEPENDENT BLIND GEMINI REVIEW (uses shared quota & optional trainer memory refs)
            self._update(camera_id, job_id, pass_num=3, progress_pct=78, stage="Pass 3/4: Independent Gemini review…")
            refs = None
            mem_fn = getattr(self.pm, "get_trainer_memory_refs", None)
            if callable(mem_fn):
                try:
                    refs = mem_fn(limit=3)
                except Exception:
                    refs = None
            gemini_result = _run_blind_gemini(
                overview,
                bursts,
                use_gemini=use_gemini,
                gemini_verifier=getattr(self.pm, "gemini_verifier", None),
                reference_examples=refs,
                job_id=job_id,
                max_requests=gemini_gateway.max_requests_per_video(),
            )

            # PASS 4: ONE FINAL ANSWER PER OBJECT & PER PERSON
            self._update(camera_id, job_id, pass_num=4, progress_pct=94, stage="Pass 4/4: Combining final verdict…")
            final_objects, timeline = fuse_final_answers(
                local_weapon_votes=local_weapon_votes,
                shot_candidates=shot_candidates,
                gemini_result=gemini_result,
                burst_thumbs=burst_thumbs,
                local_phone_seen=local_phone_seen,
            )
            final_persons = build_final_persons(
                person_weapon_votes=person_weapon_votes,
                person_frames_seen=dict(person_frames_seen),
                final_objects=final_objects,
                gemini_result=gemini_result,
            )

            completed_at = datetime.now(timezone.utc).isoformat()
            local_only = bool(gemini_result.get("local_only", False))
            self._update(
                camera_id,
                job_id,
                status="completed",
                pass_num=4,
                progress_pct=100,
                stage="Deep Analysis complete (local models only)" if local_only else "Deep Analysis complete",
                gemini_status=gemini_result.get("display", "unavailable"),
                gemini_summary=(gemini_result.get("parsed") or {}).get("summary"),
                gemini_requests_made=int(gemini_result.get("requests_made", 0)),
                local_only=local_only,
                cached=False,
                shot_candidates=shot_candidates,
                final_objects=final_objects,
                final_persons=final_persons,
                timeline=timeline,
                completed_at=completed_at,
            )
            snap = self.get_state(camera_id)
            if snap and file_sha:
                self._save_cache(file_sha, snap)
        except Exception as exc:
            logger.exception("Deep Analysis failed for camera %s", camera_id)
            self._update(camera_id, job_id, status="error", error=str(exc), stage="Deep Analysis failed")
