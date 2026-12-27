"""4-pass offline Deep Analysis for uploaded videos.

Accuracy over speed; leaves live webcam/RTSP mode completely untouched.
Never saves any image files to disk (evidence frames stay in memory as base64 JPEG URLs).
Never hard-codes results for any specific video.
"""
from __future__ import annotations

import base64
import logging
import math
import threading
import time
import uuid
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from pydantic import BaseModel, Field

from app.core.config import config_manager, env_settings
from app.events.verifier.gemini_verifier import _blur_faces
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
) -> dict[str, Any]:
    cfg = config_manager.get("models.gemini_verifier", {}) or {}
    model_id = str(cfg.get("model", "gemini-3.8-flash"))
    timeout_s = int(cfg.get("timeout_seconds", 30))
    blur_before = bool(cfg.get("blur_faces_before_upload", True))

    if not use_gemini:
        return {"status": "skipped", "display": "Gemini review disabled", "model": model_id, "parsed": None}

    api_key = (env_settings.gemini_api_key or "").strip()
    if not api_key:
        return {"status": "unavailable", "display": "AI review unavailable (GEMINI_API_KEY missing)", "model": model_id, "parsed": None}

    try:
        from google import genai
        from google.genai import types

        prompt = build_blind_gemini_prompt(
            [o["time_s"] for o in overview],
            bursts,
        )
        contents: list[Any] = [prompt]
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

        client = genai.Client(api_key=api_key, http_options=types.HttpOptions(timeout=max(45000, timeout_s * 1000)))
        response = client.models.generate_content(
            model=model_id,
            contents=contents,
            config=types.GenerateContentConfig(
                response_mime_type="application/json",
                response_schema=DeepGeminiReviewSchema,
                temperature=0.1,
            ),
        )
        parsed = DeepGeminiReviewSchema.model_validate_json(getattr(response, "text", None) or "")
        return {
            "status": "completed",
            "display": "completed",
            "model": model_id,
            "parsed": parsed.model_dump(),
        }
    except Exception as exc:
        msg = str(exc)
        low = msg.lower()
        if "429" in msg or "rate" in low or "quota" in low:
            reason = "Rate limit or quota reached"
        elif "timeout" in low or "timed out" in low or "deadline" in low:
            reason = "Request timed out"
        elif "connection" in low or "network" in low or "dns" in low:
            reason = "No internet connection"
        else:
            reason = f"{type(exc).__name__}"
        logger.warning("Deep Analysis Gemini review unavailable: %s", reason)
        return {"status": "unavailable", "display": f"AI review unavailable ({reason})", "model": model_id, "parsed": None}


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


class DeepVideoAnalyzer:
    """Manages per-camera asynchronous 4-pass Deep Analysis jobs (in-memory only, zero saved images)."""

    def __init__(self, pipeline_manager: Any) -> None:
        self.pm = pipeline_manager
        self._lock = threading.Lock()
        self._jobs: dict[int, dict[str, Any]] = {}

    def get_state(self, camera_id: int) -> dict[str, Any] | None:
        with self._lock:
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
                "gemini_status": job["gemini_status"],
                "timeline": [
                    {k: v for k, v in row.items() if k != "evidence_frames"}
                    for row in job["timeline"]
                ],
            }

    def start(self, camera_id: int, video_path: str, use_gemini: bool = True) -> dict[str, Any]:
        job_id = f"DEEP-{uuid.uuid4().hex[:8].upper()}"
        state: dict[str, Any] = {
            "job_id": job_id,
            "camera_id": camera_id,
            "status": "running",
            "pass_num": 1,
            "stage": "Pass 1/4: Opening video…",
            "progress_pct": 0,
            "current_frame": 0,
            "total_frames": 0,
            "final_objects": [],
            "timeline": [],
            "gemini_status": "pending",
            "error": None,
            "started_at": datetime.now(timezone.utc).isoformat(),
            "completed_at": None,
        }
        with self._lock:
            self._jobs[camera_id] = state

        threading.Thread(
            target=self._run_job,
            args=(camera_id, job_id, video_path, use_gemini),
            name=f"deep-analysis-{camera_id}",
            daemon=True,
        ).start()
        return dict(state)

    def _update(self, camera_id: int, job_id: str, **fields: Any) -> None:
        with self._lock:
            job = self._jobs.get(camera_id)
            if job and job["job_id"] == job_id:
                job.update(fields)

    def _run_job(self, camera_id: int, job_id: str, video_path: str, use_gemini: bool) -> None:
        try:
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
            local_phone_seen = False
            prev_wrists: dict[tuple[int, str], tuple[float, float]] = {}
            orig_imgsz = self.pm.weapons.imgsz
            self.pm.weapons.imgsz = 960
            self.pm.weapons.reset_camera(camera_id + 100000)

            idx = 0
            try:
                while True:
                    ok, frame = cap.read()
                    if not ok:
                        break
                    ts = idx / max(1e-3, fps)
                    dets = self.pm.detector.detect(frame)
                    tracks = tracker.update(frame, dets, ts)
                    self.pm.pose.estimate(frame, tracks)
                    self.pm.hands.analyze(frame, tracks, dets)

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

            # PASS 3: INDEPENDENT BLIND GEMINI REVIEW
            self._update(camera_id, job_id, pass_num=3, progress_pct=78, stage="Pass 3/4: Independent Gemini review…")
            gemini_result = _run_blind_gemini(overview, bursts, use_gemini=use_gemini)

            # PASS 4: ONE FINAL ANSWER ACROSS THE WHOLE VIDEO
            self._update(camera_id, job_id, pass_num=4, progress_pct=94, stage="Pass 4/4: Combining final verdict…")
            final_objects, timeline = fuse_final_answers(
                local_weapon_votes=local_weapon_votes,
                shot_candidates=shot_candidates,
                gemini_result=gemini_result,
                burst_thumbs=burst_thumbs,
                local_phone_seen=local_phone_seen,
            )

            self._update(
                camera_id,
                job_id,
                status="completed",
                pass_num=4,
                progress_pct=100,
                stage="Deep Analysis complete",
                gemini_status=gemini_result.get("display", "unavailable"),
                gemini_summary=(gemini_result.get("parsed") or {}).get("summary"),
                shot_candidates=shot_candidates,
                final_objects=final_objects,
                timeline=timeline,
                completed_at=datetime.now(timezone.utc).isoformat(),
            )
        except Exception as exc:
            logger.exception("Deep Analysis failed for camera %s", camera_id)
            self._update(camera_id, job_id, status="error", error=str(exc), stage="Deep Analysis failed")
