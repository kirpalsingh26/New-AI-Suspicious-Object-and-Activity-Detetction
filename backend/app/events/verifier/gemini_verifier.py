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
from app.vision.types import ModelHealth

logger = logging.getLogger(__name__)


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

    def __init__(self, client_factory: Callable[[str, int], Any] | None = None) -> None:
        self._lock = threading.Lock()
        self._client_factory = client_factory
        self._daily_date = datetime.now(timezone.utc).strftime("%Y-%m-%d")
        self._daily_calls = 0
        self._last_event_ts: dict[str, float] = {}

    def _cfg(self) -> dict[str, Any]:
        return config_manager.get("models.gemini_verifier", {}) or {}

    def _refresh_day(self) -> None:
        today = datetime.now(timezone.utc).strftime("%Y-%m-%d")
        if today != self._daily_date:
            self._daily_date = today
            self._daily_calls = 0

    def remaining_daily_calls(self) -> int:
        with self._lock:
            self._refresh_day()
            limit = int(self._cfg().get("daily_call_limit", 50))
            return max(0, limit - self._daily_calls)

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

    def _create_client(self, api_key: str, timeout_seconds: int) -> Any:
        if self._client_factory is not None:
            return self._client_factory(api_key, timeout_seconds)
        from google import genai
        from google.genai import types

        return genai.Client(
            api_key=api_key,
            http_options=types.HttpOptions(timeout=max(1000, int(timeout_seconds * 1000))),
        )

    def verify_frames(
        self,
        event_type: str,
        event_label: str,
        frames: list[np.ndarray],
        cooldown_key: str | None = None,
        force: bool = False,
    ) -> dict[str, Any]:
        cfg = self._cfg()
        model_id = str(cfg.get("model", "gemini-3.8-flash"))

        if not force and not bool(cfg.get("enabled", False)):
            return self._unavailable("Gemini second-stage verifier is disabled in settings.", model=model_id)

        api_key = (env_settings.gemini_api_key or "").strip()
        if not api_key:
            return self._unavailable("GEMINI_API_KEY is not configured in .env.", model=model_id)

        max_frames = max(4, min(8, int(cfg.get("max_frames", 6))))
        daily_limit = int(cfg.get("daily_call_limit", 50))
        cooldown_s = float(cfg.get("per_event_cooldown_seconds", 30))
        timeout_s = int(cfg.get("timeout_seconds", 15))
        blur_before = bool(cfg.get("blur_faces_before_upload", True))

        now = time.time()
        ckey = cooldown_key or event_type
        with self._lock:
            self._refresh_day()
            if not force and self._daily_calls >= daily_limit:
                return self._unavailable(f"Daily Gemini call limit reached ({daily_limit}/day).", model=model_id)
            if not force:
                last = self._last_event_ts.get(ckey)
                if last is not None and (now - last) < cooldown_s:
                    return self._unavailable(
                        f"Skipped due to per-event cooldown ({cooldown_s:.0f}s).",
                        model=model_id,
                    )
            self._daily_calls += 1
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

        prompt = build_verification_prompt(event_type, event_label, len(jpeg_parts))
        t0 = time.perf_counter()
        try:
            from google.genai import types

            client = self._create_client(api_key, timeout_s)
            contents: list[Any] = [prompt]
            for jb in jpeg_parts:
                contents.append(types.Part.from_bytes(data=jb, mime_type="image/jpeg"))

            response = client.models.generate_content(
                model=model_id,
                contents=contents,
                config=types.GenerateContentConfig(
                    response_mime_type="application/json",
                    response_schema=GeminiVerdictSchema,
                    temperature=0.1,
                ),
            )
            latency_ms = round((time.perf_counter() - t0) * 1000.0, 1)
            raw_text = getattr(response, "text", None) or ""
            parsed = GeminiVerdictSchema.model_validate_json(raw_text)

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
                "latency_ms": latency_ms,
                "disagreement": disagreement,
            }
        except ValidationError as exc:
            logger.warning("Gemini returned invalid structured JSON: %s", exc)
            return self._unavailable("Invalid structured response from Gemini.", model=model_id, frames_sent=len(jpeg_parts))
        except Exception as exc:
            msg = str(exc)
            low = msg.lower()
            if "429" in msg or "rate" in low or "quota" in low:
                reason = "Rate limit or quota reached."
            elif "timeout" in low or "timed out" in low or "deadline" in low:
                reason = "Request timed out."
            elif "connection" in low or "network" in low or "dns" in low or "resolve" in low:
                reason = "No internet connection or API unreachable."
            else:
                reason = f"Verification error: {type(exc).__name__}"
            logger.warning("Gemini verification unavailable: %s", reason)
            return self._unavailable(reason, model=model_id, frames_sent=len(jpeg_parts))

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
        now = time.monotonic()
        cooldown = float(cfg.get("per_event_cooldown_seconds", 30))
        with self._lock:
            self._refresh_day()
            limit = int(cfg.get("daily_call_limit", 50))
            if self._daily_calls >= limit:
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
            )
            if on_complete:
                try:
                    on_complete({"candidate_key": candidate_key, "result": result})
                except Exception:
                    logger.exception("Error handling Gemini candidate crop result")

        threading.Thread(target=_worker, name=f"gemini-cand-{abs(hash(candidate_key)) % 10000}", daemon=True).start()
        return True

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
