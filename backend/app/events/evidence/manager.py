from __future__ import annotations

import hashlib
import logging
import subprocess
import tempfile
import threading
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Callable

import cv2
import numpy as np

from app.core.config import config_manager
from app.db.database import SessionLocal
from app.db.models import Evidence

logger = logging.getLogger(__name__)


def _sha256_file(path: Path) -> str | None:
    if not path.exists():
        return None
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


class EvidenceManager:
    """Saves alert snapshots + 5s-pre/10s-post H.264 MP4 clips with SHA-256 integrity hash."""

    def __init__(self) -> None:
        self._ffmpeg_exe: str | None = None
        try:
            import imageio_ffmpeg

            self._ffmpeg_exe = imageio_ffmpeg.get_ffmpeg_exe()
        except Exception as exc:
            logger.warning("imageio-ffmpeg unavailable: %s", exc)

    def evidence_dir(self) -> Path:
        p = config_manager.resolve_path(str(config_manager.get("system.evidence_dir", "data/evidence")))
        p.mkdir(parents=True, exist_ok=True)
        return p

    def save_snapshot(self, alert_id: int, frame: np.ndarray) -> str | None:
        try:
            out_dir = self.evidence_dir()
            out_path = out_dir / f"alert_{alert_id}.jpg"
            cv2.imwrite(str(out_path), frame, [int(cv2.IMWRITE_JPEG_QUALITY), 88])
            return str(out_path.name)
        except Exception:
            logger.exception("Failed saving snapshot for alert %s", alert_id)
            return None

    def schedule_clip_capture(
        self,
        evidence_id: int,
        alert_id: int,
        event_ts: float,
        get_buffer_fn: Callable[[float | None], list[tuple[float, np.ndarray]]],
        fps: float = 10.0,
    ) -> None:
        pre_s = float(config_manager.get("system.evidence_pre_seconds", 5))
        post_s = float(config_manager.get("system.evidence_post_seconds", 10))

        def _worker() -> None:
            # Wait for post-event window to fill
            wait_event = threading.Event()
            wait_event.wait(timeout=max(0.5, post_s))
            frames_data = get_buffer_fn(event_ts - pre_s)
            clip_name = f"alert_{alert_id}.mp4"
            out_path = self.evidence_dir() / clip_name

            status = "unavailable"
            sha256: str | None = None
            if frames_data:
                frames = [f for t, f in frames_data if t <= event_ts + post_s + 1.0]
                if len(frames) >= 2:
                    ok = self._encode_h264(frames, out_path, max(5.0, min(fps, 15.0)))
                    if ok and out_path.exists():
                        status = "ready"
                        sha256 = _sha256_file(out_path)

            db = SessionLocal()
            try:
                ev = db.query(Evidence).filter(Evidence.id == evidence_id).first()
                if ev:
                    ev.clip_path = clip_name if status == "ready" else None
                    ev.clip_status = status
                    if sha256:
                        ev.sha256_hash = sha256
                    db.commit()
            finally:
                db.close()

        threading.Thread(target=_worker, name=f"evidence-clip-{alert_id}", daemon=True).start()

    def _encode_h264(self, frames: list[np.ndarray], out_path: Path, fps: float) -> bool:
        h, w = frames[0].shape[:2]
        # Ensure even dimensions for H.264 yuv420p
        w_even = w - (w % 2)
        h_even = h - (h % 2)
        if not self._ffmpeg_exe:
            # Fallback to OpenCV mp4v if ffmpeg missing
            fourcc = cv2.VideoWriter_fourcc(*"mp4v")
            writer = cv2.VideoWriter(str(out_path), fourcc, fps, (w_even, h_even))
            for f in frames:
                writer.write(cv2.resize(f, (w_even, h_even)))
            writer.release()
            return out_path.exists()

        with tempfile.NamedTemporaryFile(suffix=".mp4", delete=False) as tmp:
            tmp_path = Path(tmp.name)
        try:
            fourcc = cv2.VideoWriter_fourcc(*"mp4v")
            writer = cv2.VideoWriter(str(tmp_path), fourcc, fps, (w_even, h_even))
            for f in frames:
                if f.shape[1] != w_even or f.shape[0] != h_even:
                    f = cv2.resize(f, (w_even, h_even))
                writer.write(f)
            writer.release()

            cmd = [
                self._ffmpeg_exe, "-y",
                "-i", str(tmp_path),
                "-c:v", "libx264",
                "-preset", "veryfast",
                "-pix_fmt", "yuv420p",
                "-movflags", "+faststart",
                str(out_path),
            ]
            proc = subprocess.run(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=45)
            return proc.returncode == 0 and out_path.exists()
        except Exception:
            logger.exception("H.264 encode failed for %s", out_path)
            return False
        finally:
            tmp_path.unlink(missing_ok=True)

    def create_evidence_record(
        self,
        db,
        alert_id: int,
        event_id: int,
        snapshot_name: str | None,
        metadata: dict[str, Any],
        sensor_snapshot: list[dict[str, Any]] | None = None,
    ) -> Evidence:
        retention_days = int(config_manager.get("system.evidence_retention_days", 30))
        sha256 = None
        if snapshot_name:
            sha256 = _sha256_file(self.evidence_dir() / snapshot_name)
        ev = Evidence(
            alert_id=alert_id,
            event_id=event_id,
            snapshot_path=snapshot_name,
            clip_status="pending",
            metadata_json=metadata,
            sensor_snapshot_json=sensor_snapshot or [],
            sha256_hash=sha256,
            expires_at=datetime.now(timezone.utc) + timedelta(days=retention_days),
        )
        db.add(ev)
        db.commit()
        db.refresh(ev)
        return ev

    def cleanup_expired(self, db) -> int:
        now = datetime.now(timezone.utc)
        expired = db.query(Evidence).filter(Evidence.expires_at.is_not(None), Evidence.expires_at < now).all()
        removed = 0
        out_dir = self.evidence_dir()
        for ev in expired:
            for fname in (ev.snapshot_path, ev.clip_path):
                if fname:
                    (out_dir / fname).unlink(missing_ok=True)
            db.delete(ev)
            removed += 1
        if removed:
            db.commit()
        return removed
