"""Single centralized backend gateway for ALL Gemini API calls in SentinelAI.

Guarantees:
1. Every Gemini call across alerts, weapon candidate crops, live camera check,
   Deep Analysis, and Model Trainer routes exclusively through `gemini_gateway`.
2. Hidden google-genai SDK auto-retries are DISABLED (`HttpRetryOptions(attempts=1)`)
   so a single 429 never silently multiplies into 5 requests.
3. Configurable per-minute (RPM) and daily (RPD) limits persist across restarts in SQLite.
4. On 429:
   - Parses server retry delay and persists `retry_not_before_ts` in SQLite.
   - Detects exhausted daily quota and NEVER retries (blocks further calls for the UTC day).
5. Per-job `max_requests` budget guarantees one video analysis makes AT MOST 2 HTTP requests,
   including retries.
6. Every attempt/block is logged (timestamp, purpose, model, status, HTTP code, tokens, latency)
   to Python logging AND SQLite `gemini_request_logs`. Never logs or exposes the API key.
"""
from __future__ import annotations

import logging
import re
import threading
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any, Callable

from pydantic import BaseModel

from app.core.config import config_manager, env_settings
from app.db.database import SessionLocal
from app.db.models import GeminiRequestLog, GeminiUsage

logger = logging.getLogger(__name__)

_RETRY_DELAY_PATTERNS = (
    re.compile(r"retry\s+in\s+(\d+(?:\.\d+)?)\s*s", re.IGNORECASE),
    re.compile(r"retry[_-]?delay[\"'=:\s]+(\d+(?:\.\d+)?)\s*s?", re.IGNORECASE),
    re.compile(r"retry[_-]?after[\"'=:\s]+(\d+(?:\.\d+)?)", re.IGNORECASE),
)

_DAILY_QUOTA_MARKERS = (
    "perday",
    "per_day",
    "per day",
    "requestsperday",
    "generaterequestsperday",
    "rpd",
    "daily quota",
    "daily limit",
)


def _utc_day() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%d")


def _scrub_secret(text: str, secret: str) -> str:
    if not text:
        return ""
    if secret:
        return text.replace(secret, "[REDACTED]")
    return text


def _extract_http_status(exc: Exception) -> int | None:
    code = getattr(exc, "code", None)
    if isinstance(code, int):
        return code
    status_code = getattr(exc, "status_code", None)
    if isinstance(status_code, int):
        return status_code
    msg = str(exc)
    if "429" in msg:
        return 429
    if "408" in msg or "504" in msg:
        return 504
    if "400" in msg:
        return 400
    if "401" in msg:
        return 401
    if "403" in msg:
        return 403
    return None


def is_daily_quota_error(exc: Exception) -> bool:
    """Return True if a 429/quota error indicates an exhausted DAILY quota (never retry)."""
    msg = str(exc).lower()
    if any(m in msg for m in _DAILY_QUOTA_MARKERS):
        return True
    details = getattr(exc, "details", None)
    if details and any(m in str(details).lower() for m in _DAILY_QUOTA_MARKERS):
        return True
    delay = parse_retry_delay_seconds(exc)
    if delay is not None and delay >= 3600.0:
        return True
    return False


def parse_retry_delay_seconds(exc: Exception) -> float | None:
    """Extract retry delay (seconds) from API error headers, details, or message text."""
    # Check HTTP headers if present
    resp = getattr(exc, "response", None)
    headers = getattr(resp, "headers", None) if resp is not None else None
    if headers:
        ra = headers.get("retry-after") or headers.get("Retry-After")
        if ra is not None:
            try:
                return max(0.0, float(ra))
            except Exception:
                pass
    # Search error string and details dict
    blob = f"{exc} {getattr(exc, 'details', '')}"
    for pat in _RETRY_DELAY_PATTERNS:
        m = pat.search(blob)
        if m:
            try:
                return max(0.0, float(m.group(1)))
            except Exception:
                pass
    return None


def _extract_tokens(response: Any) -> tuple[int | None, int | None, int | None]:
    meta = getattr(response, "usage_metadata", None)
    if meta is None:
        return None, None, None
    pt = getattr(meta, "prompt_token_count", None)
    ot = getattr(meta, "candidates_token_count", None)
    tt = getattr(meta, "total_token_count", None)
    return (
        int(pt) if isinstance(pt, (int, float)) else None,
        int(ot) if isinstance(ot, (int, float)) else None,
        int(tt) if isinstance(tt, (int, float)) else None,
    )


@dataclass
class GatewayResult:
    ok: bool
    status: str  # ok | unavailable | rate_limited_429 | daily_quota_exhausted | timeout | blocked_rpm | blocked_rpd | blocked_budget | blocked_backoff | no_key | invalid_json | error
    display: str
    reason: str
    model: str
    text: str = ""
    http_status: int | None = None
    prompt_tokens: int | None = None
    output_tokens: int | None = None
    total_tokens: int | None = None
    latency_ms: float | None = None
    retry_after_s: float | None = None
    attempts_made: int = 0


class GeminiGateway:
    """Thread-safe, restart-persistent single entry point for every Gemini API request."""

    def __init__(
        self,
        client_factory: Callable[[str, int], Any] | None = None,
        sleep_fn: Callable[[float], None] = time.sleep,
        clock_fn: Callable[[], float] = time.time,
    ) -> None:
        self._lock = threading.Lock()
        self._client_factory = client_factory
        self._sleep_fn = sleep_fn
        self._clock_fn = clock_fn

    def set_client_factory(self, factory: Callable[[str, int], Any] | None) -> None:
        self._client_factory = factory

    def _cfg(self) -> dict[str, Any]:
        return config_manager.get("models.gemini_verifier", {}) or {}

    def model_id(self) -> str:
        return str(self._cfg().get("model", "gemini-3.8-flash"))

    def daily_call_limit(self) -> int:
        return max(1, int(self._cfg().get("daily_call_limit", 18)))

    def per_minute_call_limit(self) -> int:
        return max(1, int(self._cfg().get("per_minute_call_limit", 4)))

    def max_requests_per_video(self) -> int:
        return max(1, min(2, int(self._cfg().get("max_requests_per_video", 2))))

    def _create_client(self, api_key: str, timeout_seconds: int) -> Any:
        if self._client_factory is not None:
            return self._client_factory(api_key, timeout_seconds)
        from google import genai
        from google.genai import types

        # CRITICAL: attempts=1 disables hidden SDK 5x auto-retries on 429!
        return genai.Client(
            api_key=api_key,
            http_options=types.HttpOptions(
                timeout=max(1000, int(timeout_seconds * 1000)),
                retry_options=types.HttpRetryOptions(attempts=1),
            ),
        )

    def _get_or_create_usage(self, db: Any, day: str) -> GeminiUsage:
        row = db.query(GeminiUsage).filter(GeminiUsage.usage_date == day).first()
        if row is None:
            row = GeminiUsage(usage_date=day, call_count=0, daily_exhausted=False, retry_not_before_ts=0.0)
            db.add(row)
            db.flush()
        return row

    def _recent_minute_calls(self, db: Any, now: float) -> int:
        cutoff = now - 60.0
        return int(
            db.query(GeminiRequestLog)
            .filter(
                GeminiRequestLog.epoch_s >= cutoff,
                GeminiRequestLog.status.in_(
                    ["ok", "rate_limited_429", "daily_quota_exhausted", "timeout", "invalid_json", "error"]
                ),
            )
            .count()
        )

    def quota_snapshot(self) -> dict[str, Any]:
        now = self._clock_fn()
        day = _utc_day()
        daily_limit = self.daily_call_limit()
        rpm_limit = self.per_minute_call_limit()
        try:
            db = SessionLocal()
            try:
                row = db.query(GeminiUsage).filter(GeminiUsage.usage_date == day).first()
                used = int(row.call_count) if row else 0
                exhausted = bool(row.daily_exhausted) if row else False
                retry_nb = float(row.retry_not_before_ts) if row else 0.0
                rpm_used = self._recent_minute_calls(db, now)
            finally:
                db.close()
        except Exception:
            used, exhausted, retry_nb, rpm_used = 0, False, 0.0, 0
        backoff_s = max(0.0, round(retry_nb - now, 1))
        return {
            "calls_used": used,
            "daily_limit": daily_limit,
            "remaining_calls": 0 if exhausted else max(0, daily_limit - used),
            "daily_exhausted": exhausted,
            "minute_calls_used": rpm_used,
            "per_minute_limit": rpm_limit,
            "minute_calls_remaining": max(0, rpm_limit - rpm_used),
            "retry_backoff_seconds": backoff_s,
            "max_requests_per_video": self.max_requests_per_video(),
        }

    def _write_log(
        self,
        *,
        purpose: str,
        model: str,
        status: str,
        http_status: int | None = None,
        prompt_tokens: int | None = None,
        output_tokens: int | None = None,
        total_tokens: int | None = None,
        latency_ms: float | None = None,
        retry_after_s: float | None = None,
        job_id: str | None = None,
        note: str = "",
        api_key: str = "",
    ) -> None:
        safe_note = _scrub_secret(note, api_key)[:500]
        now = self._clock_fn()
        day = _utc_day()
        log_fn = logger.info if status == "ok" else logger.warning
        log_fn(
            "GEMINI_CALL time=%s purpose=%s model=%s status=%s http=%s tokens=%s(in=%s,out=%s) latency_ms=%s retry_after_s=%s job=%s note=%s",
            datetime.now(timezone.utc).isoformat(),
            purpose,
            model,
            status,
            http_status,
            total_tokens,
            prompt_tokens,
            output_tokens,
            latency_ms,
            retry_after_s,
            job_id or "-",
            safe_note,
        )
        try:
            db = SessionLocal()
            try:
                db.add(
                    GeminiRequestLog(
                        usage_date=day,
                        epoch_s=now,
                        purpose=purpose,
                        model=model,
                        status=status,
                        http_status=http_status,
                        prompt_tokens=prompt_tokens,
                        output_tokens=output_tokens,
                        total_tokens=total_tokens,
                        latency_ms=latency_ms,
                        retry_after_s=retry_after_s,
                        job_id=job_id,
                        note=safe_note,
                    )
                )
                db.commit()
            finally:
                db.close()
        except Exception:
            logger.exception("Failed persisting GeminiRequestLog entry")

    def recent_logs(self, limit: int = 100) -> list[dict[str, Any]]:
        db = SessionLocal()
        try:
            rows = (
                db.query(GeminiRequestLog)
                .order_by(GeminiRequestLog.id.desc())
                .limit(max(1, min(500, int(limit))))
                .all()
            )
            return [
                {
                    "id": r.id,
                    "created_at": r.created_at.isoformat() if r.created_at else None,
                    "purpose": r.purpose,
                    "model": r.model,
                    "status": r.status,
                    "http_status": r.http_status,
                    "prompt_tokens": r.prompt_tokens,
                    "output_tokens": r.output_tokens,
                    "total_tokens": r.total_tokens,
                    "latency_ms": r.latency_ms,
                    "retry_after_s": r.retry_after_s,
                    "job_id": r.job_id,
                    "note": r.note,
                }
                for r in rows
            ]
        finally:
            db.close()

    def _reserve_slot(self, *, purpose: str, model: str, job_id: str | None) -> tuple[bool, str, str, float]:
        """Atomically enforce backoff, daily exhaustion, RPD, and RPM limits in SQLite."""
        now = self._clock_fn()
        day = _utc_day()
        daily_limit = self.daily_call_limit()
        rpm_limit = self.per_minute_call_limit()
        with self._lock:
            db = SessionLocal()
            try:
                usage = self._get_or_create_usage(db, day)
                if usage.daily_exhausted:
                    db.commit()
                    return False, "daily_quota_exhausted", "Daily Gemini quota exhausted (no retries until reset).", 0.0
                if usage.retry_not_before_ts > now:
                    wait_s = round(usage.retry_not_before_ts - now, 1)
                    db.commit()
                    return False, "blocked_backoff", f"Respecting 429 retry delay ({wait_s}s remaining).", wait_s
                if usage.call_count >= daily_limit:
                    db.commit()
                    return False, "blocked_rpd", f"Daily Gemini call limit reached ({usage.call_count}/{daily_limit}).", 0.0
                rpm_used = self._recent_minute_calls(db, now)
                if rpm_used >= rpm_limit:
                    db.commit()
                    return False, "blocked_rpm", f"Per-minute Gemini limit reached ({rpm_used}/{rpm_limit} RPM).", 60.0
                usage.call_count = int(usage.call_count) + 1
                db.commit()
                return True, "ok", "", 0.0
            except Exception as exc:
                db.rollback()
                logger.warning("GeminiUsage DB check failed (%s); blocking call safely.", type(exc).__name__)
                return False, "error", "Quota store unavailable; call blocked safely.", 0.0
            finally:
                db.close()

    def _record_429_state(self, *, daily_exhausted: bool, retry_after_s: float | None) -> None:
        now = self._clock_fn()
        day = _utc_day()
        with self._lock:
            db = SessionLocal()
            try:
                usage = self._get_or_create_usage(db, day)
                if daily_exhausted:
                    usage.daily_exhausted = True
                if retry_after_s is not None and retry_after_s > 0:
                    target = now + float(retry_after_s)
                    if target > float(usage.retry_not_before_ts):
                        usage.retry_not_before_ts = target
                db.commit()
            except Exception:
                db.rollback()
            finally:
                db.close()

    def generate_json(
        self,
        *,
        purpose: str,
        contents: list[Any],
        response_schema: type[BaseModel],
        model: str | None = None,
        temperature: float = 0.1,
        timeout_seconds: int | None = None,
        job_id: str | None = None,
        max_requests: int = 1,
        allow_retry: bool = False,
        max_auto_retry_wait_s: float = 10.0,
    ) -> GatewayResult:
        """Execute a structured JSON Gemini call through the single gateway.

        - `max_requests` strictly caps total HTTP calls made by this invocation (<= 2).
        - Retries only when `allow_retry=True`, remaining budget > 0, error is NOT a daily quota 429,
          and retry delay is <= `max_auto_retry_wait_s`.
        """
        cfg = self._cfg()
        model_id = str(model or cfg.get("model", "gemini-3.8-flash"))
        timeout_s = int(timeout_seconds if timeout_seconds is not None else cfg.get("timeout_seconds", 15))
        api_key = (env_settings.gemini_api_key or "").strip()

        if not api_key:
            self._write_log(
                purpose=purpose,
                model=model_id,
                status="no_key",
                job_id=job_id,
                note="GEMINI_API_KEY missing in backend .env",
            )
            return GatewayResult(
                ok=False,
                status="no_key",
                display="AI unavailable",
                reason="GEMINI_API_KEY is not configured in backend .env.",
                model=model_id,
            )

        cap = max(1, min(2, int(max_requests)))
        attempts_made = 0

        while attempts_made < cap:
            allowed, blk_status, blk_reason, blk_wait = self._reserve_slot(
                purpose=purpose, model=model_id, job_id=job_id
            )
            if not allowed:
                self._write_log(
                    purpose=purpose,
                    model=model_id,
                    status=blk_status,
                    retry_after_s=blk_wait or None,
                    job_id=job_id,
                    note=blk_reason,
                    api_key=api_key,
                )
                return GatewayResult(
                    ok=False,
                    status=blk_status,
                    display="AI unavailable",
                    reason=blk_reason,
                    model=model_id,
                    retry_after_s=blk_wait or None,
                    attempts_made=attempts_made,
                )

            attempts_made += 1
            t0 = time.perf_counter()
            try:
                from google.genai import types

                client = self._create_client(api_key, timeout_s)
                response = client.models.generate_content(
                    model=model_id,
                    contents=contents,
                    config=types.GenerateContentConfig(
                        response_mime_type="application/json",
                        response_schema=response_schema,
                        temperature=temperature,
                    ),
                )
                latency_ms = round((time.perf_counter() - t0) * 1000.0, 1)
                raw_text = getattr(response, "text", None) or ""
                pt, ot, tt = _extract_tokens(response)
                # Validate JSON schema strictly
                response_schema.model_validate_json(raw_text)
                self._write_log(
                    purpose=purpose,
                    model=model_id,
                    status="ok",
                    http_status=200,
                    prompt_tokens=pt,
                    output_tokens=ot,
                    total_tokens=tt,
                    latency_ms=latency_ms,
                    job_id=job_id,
                    note=f"attempt {attempts_made}/{cap}",
                    api_key=api_key,
                )
                return GatewayResult(
                    ok=True,
                    status="ok",
                    display="completed",
                    reason="",
                    model=model_id,
                    text=raw_text,
                    http_status=200,
                    prompt_tokens=pt,
                    output_tokens=ot,
                    total_tokens=tt,
                    latency_ms=latency_ms,
                    attempts_made=attempts_made,
                )
            except Exception as exc:
                latency_ms = round((time.perf_counter() - t0) * 1000.0, 1)
                http_code = _extract_http_status(exc)
                msg = _scrub_secret(str(exc), api_key)
                low = msg.lower()

                if type(exc).__name__ == "ValidationError":
                    self._write_log(
                        purpose=purpose,
                        model=model_id,
                        status="invalid_json",
                        http_status=200,
                        latency_ms=latency_ms,
                        job_id=job_id,
                        note=f"Invalid structured JSON (attempt {attempts_made}/{cap})",
                        api_key=api_key,
                    )
                    return GatewayResult(
                        ok=False,
                        status="invalid_json",
                        display="AI unavailable",
                        reason="Invalid structured JSON from Gemini.",
                        model=model_id,
                        http_status=200,
                        latency_ms=latency_ms,
                        attempts_made=attempts_made,
                    )

                if http_code == 429 or "rate" in low or "quota" in low:
                    daily_hit = is_daily_quota_error(exc)
                    delay_s = parse_retry_delay_seconds(exc)
                    if daily_hit:
                        self._record_429_state(daily_exhausted=True, retry_after_s=delay_s)
                        self._write_log(
                            purpose=purpose,
                            model=model_id,
                            status="daily_quota_exhausted",
                            http_status=429,
                            latency_ms=latency_ms,
                            retry_after_s=delay_s,
                            job_id=job_id,
                            note=f"Daily quota exhausted; NOT retrying ({msg[:180]})",
                            api_key=api_key,
                        )
                        return GatewayResult(
                            ok=False,
                            status="daily_quota_exhausted",
                            display="AI unavailable",
                            reason="Daily Gemini quota exhausted (no retries).",
                            model=model_id,
                            http_status=429,
                            latency_ms=latency_ms,
                            retry_after_s=delay_s,
                            attempts_made=attempts_made,
                        )

                    # Transient per-minute 429: ALWAYS persist retry delay
                    wait_s = delay_s if delay_s is not None else 15.0
                    self._record_429_state(daily_exhausted=False, retry_after_s=wait_s)
                    self._write_log(
                        purpose=purpose,
                        model=model_id,
                        status="rate_limited_429",
                        http_status=429,
                        latency_ms=latency_ms,
                        retry_after_s=wait_s,
                        job_id=job_id,
                        note=f"429 rate limited; retry_after={wait_s}s (attempt {attempts_made}/{cap})",
                        api_key=api_key,
                    )
                    if allow_retry and attempts_made < cap and wait_s <= max_auto_retry_wait_s:
                        self._sleep_fn(wait_s)
                        continue
                    return GatewayResult(
                        ok=False,
                        status="rate_limited_429",
                        display="AI unavailable",
                        reason=f"Rate limit hit (429). Retry after {wait_s:.0f}s.",
                        model=model_id,
                        http_status=429,
                        latency_ms=latency_ms,
                        retry_after_s=wait_s,
                        attempts_made=attempts_made,
                    )

                if "timeout" in low or "timed out" in low or "deadline" in low or http_code == 504:
                    self._write_log(
                        purpose=purpose,
                        model=model_id,
                        status="timeout",
                        http_status=http_code,
                        latency_ms=latency_ms,
                        job_id=job_id,
                        note=f"Request timed out (attempt {attempts_made}/{cap})",
                        api_key=api_key,
                    )
                    if allow_retry and attempts_made < cap:
                        self._sleep_fn(1.0)
                        continue
                    return GatewayResult(
                        ok=False,
                        status="timeout",
                        display="AI unavailable",
                        reason="Request timed out.",
                        model=model_id,
                        http_status=http_code,
                        latency_ms=latency_ms,
                        attempts_made=attempts_made,
                    )

                status_lbl = "error"
                reason = f"Verification error: {type(exc).__name__}"
                if "connection" in low or "network" in low or "dns" in low or "resolve" in low:
                    reason = "No internet connection or API unreachable."
                self._write_log(
                    purpose=purpose,
                    model=model_id,
                    status=status_lbl,
                    http_status=http_code,
                    latency_ms=latency_ms,
                    job_id=job_id,
                    note=f"{reason} ({msg[:160]})",
                    api_key=api_key,
                )
                return GatewayResult(
                    ok=False,
                    status=status_lbl,
                    display="AI unavailable",
                    reason=reason,
                    model=model_id,
                    http_status=http_code,
                    latency_ms=latency_ms,
                    attempts_made=attempts_made,
                )

        return GatewayResult(
            ok=False,
            status="blocked_budget",
            display="AI unavailable",
            reason=f"Request budget exhausted ({cap} max).",
            model=model_id,
            attempts_made=attempts_made,
        )


# Singleton gateway used across the entire backend
gemini_gateway = GeminiGateway()
