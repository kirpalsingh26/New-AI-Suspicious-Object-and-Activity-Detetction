from __future__ import annotations

import logging
import threading
import time
from datetime import datetime, timezone
from typing import Any, Callable, Literal

import cv2
import numpy as np
from pydantic import BaseModel, Field, ValidationError

from app.core.config import config_manager, env_settings
from app.db.database import SessionLocal
from app.db.models import Alert
from app.services.gemini_gateway import GeminiGateway, gemini_gateway
from app.vision.types import ModelHealth

logger = logging.getLogger(__name__)


class LiveGeminiPersonResult(BaseModel):
    weapon: Literal["none", "gun", "knife", "other", "uncertain"] = Field(
        description="Visible weapon class held or carried by this person: none, gun, knife, other, or uncertain."
    )
    holder: str = Field(
        description="Holder identifier matching the provided local track label when possible (e.g., 'person #1'), or 'person left'/'untracked'."
    )
    action: str = Field(
        description="Observable physical action (e.g., standing, walking, holding object, pointing, aiming, waving, fighting, uncertain)."
    )
    reason: str = Field(
        description="Short factual rationale based strictly on visible pixels."
    )


class LiveGeminiCheckSchema(BaseModel):
    persons: list[LiveGeminiPersonResult] = Field(
        default_factory=list,
        description="Strictly ONE entry per visible person in the burst frames.",
    )
    summary: str = Field(
        default="",
        description="One-sentence factual summary of the scene.",
    )


def _canonical_weapon_bucket(label: str) -> str:
    low = (label or "").strip().lower()
    if not low or low in {"none", "nothing", "no weapon", "empty"}:
        return "none"
    if any(t in low for t in ("gun", "handgun", "pistol", "rifle", "shotgun", "firearm", "revolver")):
        return "gun"
    if any(t in low for t in ("knife", "blade", "dagger", "sword", "machete")):
        return "knife"
    if "uncertain" in low or "review" in low or "possible" in low:
        return "uncertain"
    if any(t in low for t in ("bat", "club", "axe", "scissor", "stick", "rod", "weapon", "other")):
        return "other"
    return "none"


_WEAPON_PRIORITY = {"gun": 4, "knife": 3, "other": 2, "uncertain": 1, "none": 0}


class GeminiVerdictSchema(BaseModel):
    verdict: Literal["confirmed", "rejected", "uncertain"] = Field(
        description="Whether the observable objects and motion in the frames match the reported local event type."
    )
    description: str = Field(
        description="Objective, factual summary of what is visibly happening in the frames."
    )
    visible_objects: list[str] = Field(
        default_factory=list,
        description="Concrete objects visible in the frames (e.g., person, backpack, chair, car, toy).",
    )
    reason: str = Field(
        description="Concise rationale for the verdict based solely on visible evidence."
    )


def _sample_key_frames(frames: list[np.ndarray], max_frames: int) -> list[np.ndarray]:
    """Select between 4 and 8 evenly spaced key frames (or all if fewer exist)."""
    if not frames:
        return []
    target = max(4, min(8, int(max_frames)))
    if len(frames) <= target:
        return list(frames)
    idxs = np.linspace(0, len(frames) - 1, num=target, dtype=int)
    return [frames[int(i)] for i in idxs]


def _blur_faces(frame: np.ndarray) -> np.ndarray:
    """Best-effort local face blur using OpenCV Haar cascade before frames leave the machine."""
    out = frame.copy()
    try:
        cascade_path = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
        cascade = cv2.CascadeClassifier(cascade_path)
        if cascade.empty():
            return out
        gray = cv2.cvtColor(out, cv2.COLOR_BGR2GRAY)
        faces = cascade.detectMultiScale(gray, scaleFactor=1.15, minNeighbors=4, minSize=(28, 28))
        for (x, y, w, h) in faces:
            roi = out[y : y + h, x : x + w]
            if roi.size > 0:
                k = max(21, (min(w, h) // 2) | 1)
                out[y : y + h, x : x + w] = cv2.GaussianBlur(roi, (k, k), 0)
    except Exception:
        # Never crash verification because of blur helper
        pass
    return out


def build_verification_prompt(event_type: str, event_label: str, num_frames: int) -> str:
    return (
        f"You are a second-stage video event verifier reviewing {num_frames} sequential key frames "
        f"from a surveillance alert.\n"
        f"Local system reported event: '{event_type}' ({event_label}).\n\n"
        "Strict rules:\n"
        "- Do NOT identify any person, name individuals, or guess demographics (age, gender, race).\n"
        "- Do NOT infer emotion, morality, or criminal intent from a person's appearance or clothing.\n"
        "- Judge ONLY observable objects, body positions, and visible changes across these frames.\n"
        "- Return verdict 'confirmed' only if the visible frames clearly support the reported event type, "
        "'rejected' if the frames clearly contradict it (e.g., harmless object or empty scene), "
        "or 'uncertain' if frames are unclear, blurred, occluded, or ambiguous.\n"
        "- Return valid JSON matching the required schema."
    )


def _encode_jpeg_bytes(frame: np.ndarray, max_dim: int = 768) -> bytes | None:
    h, w = frame.shape[:2]
    scale = min(1.0, max_dim / max(1, max(h, w)))
    resized = cv2.resize(frame, (int(w * scale), int(h * scale))) if scale < 1.0 else frame
    ok, buf = cv2.imencode(".jpg", resized, [int(cv2.IMWRITE_JPEG_QUALITY), 80])
    return buf.tobytes() if ok else None


class GeminiVerifier:
    """Async second-stage verifier backed by the official google-genai SDK.

    Guarantees:
    - Never streams continuous video (only 4–8 key frames on local alert events).
    - Disabled by default (`models.gemini_verifier.enabled: false`).
    - Enforces daily call limit and per-event cooldown.
    - Never deletes or silently downgrades a local alert.
    - Returns explicit 'AI review unavailable' on missing key, errors, timeouts, rate limits, or invalid JSON.
    """

    def __init__(self, client_factory: Callable[[str, int], Any] | None = None, gateway: GeminiGateway | None = None) -> None:
        self._lock = threading.Lock()
        self._client_factory = client_factory
        # Route ALL calls through GeminiGateway (never instantiate genai.Client here)
        self.gateway = gateway if gateway is not None else (
            GeminiGateway(client_factory=client_factory) if client_factory is not None else gemini_gateway
        )
        self._last_event_ts: dict[str, float] = {}

    def _cfg(self) -> dict[str, Any]:
        return config_manager.get("models.gemini_verifier", {}) or {}

    def daily_call_limit(self) -> int:
        return self.gateway.daily_call_limit()

    def daily_calls_used(self) -> int:
        return int(self.gateway.quota_snapshot()["calls_used"])

    def remaining_daily_calls(self) -> int:
        return int(self.gateway.quota_snapshot()["remaining_calls"])

    def quota_snapshot(self) -> dict[str, Any]:
        return self.gateway.quota_snapshot()

    def _unavailable(self, reason: str, model: str | None = None, frames_sent: int = 0) -> dict[str, Any]:
        return {
            "status": "unavailable",
            "verdict": "unavailable",
            "display": "AI review unavailable",
            "description": "",
            "visible_objects": [],
            "reason": reason,
            "model": model or str(self._cfg().get("model", "gemini-3.8-flash")),
            "frames_sent": frames_sent,
            "latency_ms": None,
            "disagreement": False,
        }

    def verify_frames(
        self,
        event_type: str,
        event_label: str,
        frames: list[np.ndarray],
        cooldown_key: str | None = None,
        force: bool = False,
        purpose: str = "alert_verify",
    ) -> dict[str, Any]:
        cfg = self._cfg()
        model_id = str(cfg.get("model", "gemini-3.8-flash"))

        if not force and not bool(cfg.get("enabled", False)):
            return self._unavailable("Gemini second-stage verifier is disabled in settings.", model=model_id)

        max_frames = max(4, min(8, int(cfg.get("max_frames", 6))))
        cooldown_s = float(cfg.get("per_event_cooldown_seconds", 30))
        timeout_s = int(cfg.get("timeout_seconds", 15))
        blur_before = bool(cfg.get("blur_faces_before_upload", True))

        now = time.time()
        ckey = cooldown_key or event_type
        if not force:
            with self._lock:
                last = self._last_event_ts.get(ckey)
                if last is not None and (now - last) < cooldown_s:
                    return self._unavailable(
                        f"Skipped due to per-event cooldown ({cooldown_s:.0f}s).",
                        model=model_id,
                    )
                self._last_event_ts[ckey] = now

        sampled = _sample_key_frames(frames, max_frames)
        if not sampled:
            return self._unavailable("No key frames available for review.", model=model_id)

        jpeg_parts: list[bytes] = []
        for f in sampled:
            proc = _blur_faces(f) if blur_before else f
            jb = _encode_jpeg_bytes(proc)
            if jb:
                jpeg_parts.append(jb)
        if not jpeg_parts:
            return self._unavailable("Failed encoding key frames for review.", model=model_id)

        from google.genai import types

        prompt = build_verification_prompt(event_type, event_label, len(jpeg_parts))
        contents: list[Any] = [prompt]
        for jb in jpeg_parts:
            contents.append(types.Part.from_bytes(data=jb, mime_type="image/jpeg"))

        gw_res = self.gateway.generate_json(
            purpose=purpose,
            contents=contents,
            response_schema=GeminiVerdictSchema,
            model=model_id,
            temperature=0.1,
            timeout_seconds=timeout_s,
            max_requests=1,
            allow_retry=False,
        )
        if not gw_res.ok:
            return self._unavailable(gw_res.reason, model=model_id, frames_sent=len(jpeg_parts))

        parsed = GeminiVerdictSchema.model_validate_json(gw_res.text)
        disagreement = parsed.verdict in {"rejected", "uncertain"}
        return {
            "status": "completed",
            "verdict": parsed.verdict,
            "display": parsed.verdict,
            "description": parsed.description,
            "visible_objects": parsed.visible_objects,
            "reason": parsed.reason,
            "model": model_id,
            "frames_sent": len(jpeg_parts),
            "faces_blurred_before_upload": blur_before,
            "latency_ms": gw_res.latency_ms,
            "total_tokens": gw_res.total_tokens,
            "disagreement": disagreement,
        }

    def verify_alert_async(
        self,
        alert_id: int,
        event_type: str,
        event_label: str,
        frames: list[np.ndarray],
        cooldown_key: str | None = None,
        on_complete: Callable[[dict[str, Any]], None] | None = None,
    ) -> None:
        cfg = self._cfg()
        if not bool(cfg.get("enabled", False)):
            return

        # Mark pending immediately without delaying the local alert
        def _worker() -> None:
            result = self.verify_frames(
                event_type=event_type,
                event_label=event_label,
                frames=frames,
                cooldown_key=cooldown_key,
            )
            db = SessionLocal()
            try:
                alert = db.query(Alert).filter(Alert.id == alert_id).first()
                if alert:
                    # NEVER delete alert or downgrade severity/status!
                    alert.ai_verdict = result["verdict"]
                    alert.ai_disagreement = bool(result.get("disagreement", False))
                    alert.ai_review_json = result
                    db.commit()
            except Exception:
                db.rollback()
                logger.exception("Failed persisting Gemini review for alert %s", alert_id)
            finally:
                db.close()

            if on_complete:
                try:
                    on_complete({
                        "id": alert_id,
                        "ai_verdict": result["verdict"],
                        "ai_disagreement": bool(result.get("disagreement", False)),
                        "ai_review_json": result,
                    })
                except Exception:
                    logger.exception("Error broadcasting Gemini review update")

        threading.Thread(target=_worker, name=f"gemini-verify-{alert_id}", daemon=True).start()

    def verify_weapon_candidate_async(
        self,
        candidate_key: str,
        label: str,
        crop_frame: np.ndarray,
        on_complete: Callable[[dict[str, Any]], None] | None = None,
    ) -> bool:
        """Send a single suspicious weapon-candidate / 'cell phone'-in-hand crop even before an alert fires.

        Strictly gated by enabled flag, daily_call_limit, and per_event_cooldown_seconds.
        Never blocks video inference.
        """
        cfg = self._cfg()
        if not bool(cfg.get("enabled", False)) or crop_frame is None or crop_frame.size == 0:
            return False
        now = time.time()
        cooldown = float(cfg.get("per_event_cooldown_seconds", 30))
        with self._lock:
            snap = self.gateway.quota_snapshot()
            if snap["remaining_calls"] <= 0 or snap["minute_calls_remaining"] <= 0:
                return False
            last = self._last_event_ts.get(candidate_key)
            if last is not None and (now - last) < cooldown:
                return False
            self._last_event_ts[candidate_key] = now

        def _worker() -> None:
            result = self.verify_frames(
                event_type="weapon_candidate",
                event_label=label,
                frames=[crop_frame.copy()],
                cooldown_key=None,
                force=True,
                purpose="weapon_candidate",
            )
            if on_complete:
                try:
                    on_complete({"candidate_key": candidate_key, "result": result})
                except Exception:
                    logger.exception("Error handling Gemini candidate crop result")

        threading.Thread(target=_worker, name=f"gemini-cand-{abs(hash(candidate_key)) % 10000}", daemon=True).start()
        return True

    def check_live_burst(
        self,
        frames: list[np.ndarray],
        local_persons: list[dict[str, Any]],
        trigger_reason: str = "interval",
        cooldown_key: str | None = None,
        cooldown_seconds: float | None = None,
        reference_examples: list[dict[str, Any]] | None = None,
    ) -> dict[str, Any]:
        """Run a structured live burst check returning ONE weapon/action answer per person.

        Never writes any image to disk. Shares the persistent daily call limit.
        Returns explicit display='AI unavailable' on missing key, quota exhaustion, timeouts, or errors.
        """
        cfg = self._cfg()
        model_id = str(cfg.get("model", "gemini-3.8-flash"))
        quota = self.quota_snapshot()

        if not frames:
            return {
                "status": "unavailable",
                "display": "AI unavailable",
                "reason": "No burst frames available.",
                "persons": [],
                "disagreements_count": 0,
                "summary": "",
                "model": model_id,
                "frames_sent": 0,
                "latency_ms": None,
                **quota,
            }

        max_burst = max(2, min(6, int(cfg.get("live_burst_frames", 4))))
        cooldown_s = float(cooldown_seconds if cooldown_seconds is not None else cfg.get("live_check_cooldown_seconds", 15))
        timeout_s = int(cfg.get("timeout_seconds", 15))
        blur_before = bool(cfg.get("blur_faces_before_upload", True))

        now = time.time()
        ckey = cooldown_key or "live_default"
        with self._lock:
            last = self._last_event_ts.get(ckey)
            if last is not None and (now - last) < cooldown_s:
                rem_cd = round(cooldown_s - (now - last), 1)
                return {
                    "status": "cooldown",
                    "display": f"Cooldown ({rem_cd}s)",
                    "reason": f"Waiting for cooldown ({rem_cd}s remaining).",
                    "persons": [],
                    "disagreements_count": 0,
                    "summary": "",
                    "model": model_id,
                    "frames_sent": 0,
                    "latency_ms": None,
                    **self.quota_snapshot(),
                }
            self._last_event_ts[ckey] = now

        # Evenly sample short burst (never every frame)
        if len(frames) > max_burst:
            idxs = np.linspace(0, len(frames) - 1, num=max_burst, dtype=int)
            sampled = [frames[int(i)] for i in idxs]
        else:
            sampled = list(frames)

        jpeg_parts: list[bytes] = []
        for f in sampled:
            proc = _blur_faces(f) if blur_before else f
            jb = _encode_jpeg_bytes(proc, max_dim=768)
            if jb:
                jpeg_parts.append(jb)

        if not jpeg_parts:
            return {
                "status": "unavailable",
                "display": "AI unavailable",
                "reason": "Failed encoding burst frames.",
                "persons": [],
                "disagreements_count": 0,
                "summary": "",
                "model": model_id,
                "frames_sent": 0,
                "latency_ms": None,
                **self.quota_snapshot(),
            }

        person_lines = []
        for lp in local_persons:
            tid = lp.get("track_id")
            lw = lp.get("local_weapon") or "none"
            act = lp.get("activity") or "unknown"
            person_lines.append(f"- person #{tid} (local activity hint: {act})")
        if not person_lines:
            person_lines.append("- No person track IDs provided; return one entry per visibly present person or an empty list.")

        prompt_parts = [
            f"You are inspecting a short burst of {len(jpeg_parts)} sequential live-camera frames (trigger: {trigger_reason}).",
            "Tracked persons detected locally:",
            *person_lines,
            "",
            "Rules:",
            "- Return strictly JSON matching the schema.",
            "- Return strictly ONE entry per visible person in `persons`.",
            "- For `holder`, use the matching label (e.g. 'person #1') if clear, otherwise a neutral spatial description (e.g. 'person left').",
            "- For `weapon`, choose ONLY from: none, gun, knife, other, uncertain.",
            "- Do NOT identify individuals or infer demographics, emotion, or intent.",
            "- If blurred/occluded/ambiguous, choose 'uncertain' and state why in `reason`.",
        ]
        if reference_examples:
            prompt_parts.append("\nApproved reference examples from the user's trainer memory:")
            for ex in reference_examples[:4]:
                prompt_parts.append(
                    f"- Label: {ex.get('label', 'unknown')} | Notes: {ex.get('description', '')[:160]}"
                )
        prompt = "\n".join(prompt_parts)

        from google.genai import types

        contents: list[Any] = [prompt]
        if reference_examples:
            for ex in reference_examples[:4]:
                rb = ex.get("image_bytes")
                if rb:
                    contents.append(f"[Reference example: {ex.get('label', 'unknown')}]")
                    contents.append(types.Part.from_bytes(data=rb, mime_type="image/jpeg"))
        for jb in jpeg_parts:
            contents.append(types.Part.from_bytes(data=jb, mime_type="image/jpeg"))

        gw_res = self.gateway.generate_json(
            purpose="live_camera_check",
            contents=contents,
            response_schema=LiveGeminiCheckSchema,
            model=model_id,
            temperature=0.1,
            timeout_seconds=timeout_s,
            max_requests=1,
            allow_retry=False,
        )
        if not gw_res.ok:
            return {
                "status": "unavailable",
                "display": "AI unavailable",
                "reason": gw_res.reason,
                "persons": [],
                "disagreements_count": 0,
                "summary": "",
                "model": model_id,
                "frames_sent": len(jpeg_parts),
                "latency_ms": gw_res.latency_ms,
                **self.quota_snapshot(),
            }

        latency_ms = gw_res.latency_ms
        parsed = LiveGeminiCheckSchema.model_validate_json(gw_res.text)

        # Enforce strictly ONE answer per holder
        try:
            deduped: dict[str, dict[str, Any]] = {}
            local_by_holder: dict[str, dict[str, Any]] = {}
            for lp in local_persons:
                key = f"person #{lp.get('track_id')}"
                local_by_holder[key] = lp

            for entry in parsed.persons:
                h_norm = (entry.holder or "unknown").strip().lower()
                # Normalize "#1" / "track 1" -> "person #1" when possible
                if h_norm.startswith("#") and h_norm[1:].isdigit():
                    h_norm = f"person {h_norm}"
                elif h_norm.startswith("person ") and h_norm.split()[-1].isdigit():
                    h_norm = f"person #{h_norm.split()[-1]}"
                item = {
                    "holder": h_norm,
                    "weapon": entry.weapon,
                    "action": entry.action.strip() or "unknown",
                    "reason": entry.reason.strip(),
                }
                prev = deduped.get(h_norm)
                if prev is None or _WEAPON_PRIORITY.get(item["weapon"], 0) > _WEAPON_PRIORITY.get(prev["weapon"], 0):
                    deduped[h_norm] = item

            # Align every local person beside its Gemini result and flag disagreements
            combined_rows: list[dict[str, Any]] = []
            used_holders: set[str] = set()
            for lp in local_persons:
                h_key = f"person #{lp.get('track_id')}"
                local_raw = str(lp.get("local_weapon") or "none")
                local_bucket = _canonical_weapon_bucket(local_raw)
                g_row = deduped.get(h_key)
                if g_row is not None:
                    used_holders.add(h_key)
                elif len(local_persons) == 1 and len(deduped) == 1:
                    only_k, only_v = next(iter(deduped.items()))
                    g_row = only_v
                    used_holders.add(only_k)
                if g_row is not None:
                    gem_weapon = g_row["weapon"]
                    disagree = gem_weapon != local_bucket
                    combined_rows.append({
                        "holder": h_key,
                        "track_id": lp.get("track_id"),
                        "local_weapon": local_raw,
                        "local_bucket": local_bucket,
                        "weapon": gem_weapon,
                        "action": g_row["action"],
                        "reason": g_row["reason"],
                        "disagreement": disagree,
                    })
                else:
                    # Gemini did not mention this person explicitly
                    disagree = local_bucket != "none"
                    combined_rows.append({
                        "holder": h_key,
                        "track_id": lp.get("track_id"),
                        "local_weapon": local_raw,
                        "local_bucket": local_bucket,
                        "weapon": "uncertain",
                        "action": "not reported",
                        "reason": "Person was not clearly matched in Gemini response.",
                        "disagreement": disagree,
                    })

            # Include any extra visible persons Gemini saw that local tracker didn't list
            for hk, gv in deduped.items():
                if hk in used_holders:
                    continue
                combined_rows.append({
                    "holder": hk,
                    "track_id": None,
                    "local_weapon": "not tracked",
                    "local_bucket": "none",
                    "weapon": gv["weapon"],
                    "action": gv["action"],
                    "reason": gv["reason"],
                    "disagreement": gv["weapon"] != "none",
                })

            disagreements_count = sum(1 for r in combined_rows if r["disagreement"])
            return {
                "status": "completed",
                "display": "Disagreement flagged" if disagreements_count else "OK",
                "reason": "",
                "persons": combined_rows,
                "disagreements_count": disagreements_count,
                "summary": parsed.summary,
                "model": model_id,
                "frames_sent": len(jpeg_parts),
                "faces_blurred_before_upload": blur_before,
                "latency_ms": latency_ms,
                **self.quota_snapshot(),
            }
        except Exception as exc:
            logger.warning("Live Gemini post-processing error: %s", type(exc).__name__)
            return {
                "status": "unavailable",
                "display": "AI unavailable",
                "reason": f"Error: {type(exc).__name__}",
                "persons": [],
                "disagreements_count": 0,
                "summary": "",
                "model": model_id,
                "frames_sent": len(jpeg_parts),
                "latency_ms": latency_ms,
                **self.quota_snapshot(),
            }

    def health(self) -> ModelHealth:
        cfg = self._cfg()
        enabled = bool(cfg.get("enabled", False))
        has_key = bool((env_settings.gemini_api_key or "").strip())
        model_id = str(cfg.get("model", "gemini-3.8-flash"))
        if enabled and has_key:
            status = "ready"
            details = f"Enabled ({model_id}); async second-stage verifier active."
        elif not enabled:
            status = "unavailable"
            details = f"Disabled by default in Settings ({model_id}). Enable to run async second-stage verification."
        else:
            status = "unavailable"
            details = "Enabled, but GEMINI_API_KEY is missing in .env."
        return ModelHealth(
            model_key="gemini_verifier",
            provider="google_genai",
            version=model_id,
            file_path=None,
            status=status,
            details=details,
            metrics={
                "enabled": enabled,
                "api_key_set": has_key,
                "daily_calls_remaining": self.remaining_daily_calls(),
                "daily_call_limit": int(cfg.get("daily_call_limit", 50)),
                "max_frames": max(4, min(8, int(cfg.get("max_frames", 6)))),
                "blur_faces_before_upload": bool(cfg.get("blur_faces_before_upload", True)),
            },
        )
