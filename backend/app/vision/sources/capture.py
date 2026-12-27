from __future__ import annotations

import logging
import queue
import threading
import time
from collections import deque
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from app.core.config import PROJECT_ROOT, config_manager
from app.vision.types import FramePacket

logger = logging.getLogger(__name__)

MIN_LOOP_GAP_SECONDS = 0.5


class VideoSourceWorker:
    """Dedicated capture thread with bounded queue (drops oldest frames), auto-reconnect,
    and non-destructive A-B loop / seek / frame-step playback controls for uploaded files.

    Never modifies, cuts, or re-encodes the original video file.
    """

    def __init__(
        self,
        camera_id: int,
        source_type: str,
        source_uri: str,
        queue_size: int = 4,
        target_fps: float = 15.0,
        pre_buffer_seconds: float = 6.0,
        loop_file: bool = True,
    ) -> None:
        self.camera_id = camera_id
        self.source_type = source_type
        self.source_uri = source_uri
        self.target_fps = max(1.0, float(target_fps))
        self.loop_file = loop_file

        self.frame_queue: queue.Queue[FramePacket] = queue.Queue(maxsize=max(1, queue_size))
        self._stop_event = threading.Event()
        self._thread: threading.Thread | None = None

        self.status: str = "offline"
        self.last_error: str = ""
        self.width: int = 0
        self.height: int = 0
        self.fps: float = 0.0
        self.last_frame_time: float = 0.0
        self.reconnect_attempts: int = 0
        self._frame_index: int = 0

        # Non-destructive file playback & A-B loop state
        self._ctrl_lock = threading.Lock()
        self.src_fps: float = self.target_fps
        self.total_frames: int = 0
        self.duration_s: float = 0.0
        self.current_frame_pos: int = 0
        self.current_time_s: float = 0.0
        self.paused: bool = False
        self.loop_enabled: bool = False
        self.loop_start_s: float | None = None
        self.loop_end_s: float | None = None
        self.loop_pass: int = 0
        self.seek_epoch: int = 0
        self.is_replay: bool = False
        self._max_seen_time_s: float = -1.0
        self._pending_seek_s: float | None = None
        self._pending_steps: deque[int] = deque()

        self._ring_lock = threading.Lock()
        self._ring_max_seconds = max(6.0, pre_buffer_seconds)
        self._ring_buffer: deque[tuple[float, np.ndarray]] = deque()

    def start(self) -> None:
        if self._thread and self._thread.is_alive():
            return
        self._stop_event.clear()
        self._thread = threading.Thread(target=self._run, name=f"cam-cap-{self.camera_id}", daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._stop_event.set()
        if self._thread and self._thread.is_alive():
            self._thread.join(timeout=3.0)
        self.status = "offline"

    def get_latest(self, timeout: float = 0.1) -> FramePacket | None:
        try:
            return self.frame_queue.get(timeout=timeout)
        except queue.Empty:
            return None

    def _flush_queue(self) -> None:
        while True:
            try:
                self.frame_queue.get_nowait()
            except queue.Empty:
                break

    def set_paused(self, paused: bool) -> dict[str, Any]:
        with self._ctrl_lock:
            self.paused = bool(paused)
        return self.timeline_state()

    def seek_seconds(self, sec: float) -> dict[str, Any]:
        if self.source_type != "file":
            return self.timeline_state()
        with self._ctrl_lock:
            dur = max(0.0, self.duration_s)
            clamped = max(0.0, min(dur, float(sec))) if dur > 0 else max(0.0, float(sec))
            self._pending_seek_s = clamped
            self._pending_steps.clear()
            self.seek_epoch += 1
            if clamped <= self._max_seen_time_s - 0.1:
                self.is_replay = True
        self._flush_queue()
        return self.timeline_state()

    def step_frames(self, delta: int) -> dict[str, Any]:
        if self.source_type != "file":
            return self.timeline_state()
        with self._ctrl_lock:
            self.paused = True
            self._pending_steps.append(int(delta))
            self.seek_epoch += 1
            if delta < 0:
                self.is_replay = True
        self._flush_queue()
        return self.timeline_state()

    def set_ab_loop(self, enabled: bool, start_s: float | None, end_s: float | None) -> dict[str, Any]:
        if self.source_type != "file":
            return self.timeline_state()
        with self._ctrl_lock:
            dur = self.duration_s
            if start_s is not None and end_s is not None:
                s = max(0.0, float(start_s))
                e = float(end_s)
                if dur > 0:
                    s = min(s, max(0.0, dur - MIN_LOOP_GAP_SECONDS))
                    e = min(e, dur)
                if (e - s) < MIN_LOOP_GAP_SECONDS:
                    raise ValueError(f"Start must be before End by at least {MIN_LOOP_GAP_SECONDS:.1f}s.")
                self.loop_start_s = round(s, 3)
                self.loop_end_s = round(e, 3)
            self.loop_enabled = bool(enabled and self.loop_start_s is not None and self.loop_end_s is not None)
            if self.loop_enabled and self.loop_start_s is not None and self.loop_end_s is not None:
                if self.current_time_s < self.loop_start_s or self.current_time_s > self.loop_end_s:
                    self._pending_seek_s = self.loop_start_s
                    self.seek_epoch += 1
        self._flush_queue()
        return self.timeline_state()

    def clear_ab_loop(self) -> dict[str, Any]:
        with self._ctrl_lock:
            self.loop_enabled = False
            self.loop_start_s = None
            self.loop_end_s = None
        return self.timeline_state()

    def timeline_state(self) -> dict[str, Any]:
        with self._ctrl_lock:
            return {
                "source_type": self.source_type,
                "supports_seek": self.source_type == "file",
                "duration_s": round(self.duration_s, 3),
                "total_frames": self.total_frames,
                "src_fps": round(self.src_fps, 3),
                "current_frame": self.current_frame_pos,
                "current_time_s": round(self.current_time_s, 3),
                "paused": self.paused,
                "loop_enabled": self.loop_enabled,
                "loop_start_s": self.loop_start_s,
                "loop_end_s": self.loop_end_s,
                "loop_pass": self.loop_pass,
                "is_replay": self.is_replay,
                "seek_epoch": self.seek_epoch,
                "status": self.status,
            }

    def get_buffer_snapshot(self, since_ts: float | None = None) -> list[tuple[float, np.ndarray]]:
        with self._ring_lock:
            if since_ts is None:
                return [(t, f.copy()) for t, f in self._ring_buffer]
            return [(t, f.copy()) for t, f in self._ring_buffer if t >= since_ts]

    def _open_capture(self) -> cv2.VideoCapture | None:
        uri: int | str = self.source_uri
        if self.source_type == "webcam":
            try:
                uri = int(self.source_uri)
            except ValueError:
                uri = 0
            cap = cv2.VideoCapture(uri)
        elif self.source_type == "file":
            p = Path(self.source_uri)
            if not p.is_absolute():
                p = PROJECT_ROOT / p
            if not p.exists():
                self.last_error = f"Video file not found: {p}"
                return None
            cap = cv2.VideoCapture(str(p))
        elif self.source_type == "rtsp":
            cap = cv2.VideoCapture(self.source_uri, cv2.CAP_FFMPEG)
            cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        else:
            self.last_error = f"Unsupported source_type: {self.source_type}"
            return None

        if not cap.isOpened():
            cap.release()
            self.last_error = f"Failed to open source: {self.source_uri}"
            return None
        return cap

    def _run(self) -> None:
        min_interval = 1.0 / self.target_fps
        backoff = 1.0
        while not self._stop_event.is_set():
            cap = self._open_capture()
            if cap is None:
                self.status = "offline"
                self.reconnect_attempts += 1
                self._stop_event.wait(min(backoff, 10.0))
                backoff = min(backoff * 1.5, 10.0)
                continue

            backoff = 1.0
            self.status = "online"
            self.last_error = ""
            src_fps = cap.get(cv2.CAP_PROP_FPS) or self.target_fps
            if src_fps <= 0 or src_fps > 120:
                src_fps = self.target_fps
            total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0) if self.source_type == "file" else 0
            duration_s = (total_frames / src_fps) if (total_frames > 0 and src_fps > 0) else 0.0

            with self._ctrl_lock:
                self.src_fps = float(src_fps)
                self.total_frames = total_frames
                self.duration_s = float(duration_s)

            pace = 1.0 / min(self.target_fps, src_fps) if self.source_type == "file" else min_interval
            self.width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
            self.height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)

            fps_counter_t0 = time.monotonic()
            fps_frames = 0
            consecutive_failures = 0

            try:
                while not self._stop_event.is_set():
                    t_start = time.monotonic()
                    forced_emit = False
                    forced_pos: int | None = None
                    iter_epoch = 0
                    iter_replay = False
                    if self.source_type == "file":
                        with self._ctrl_lock:
                            pending_seek = self._pending_seek_s
                            pending_step = self._pending_steps.popleft() if self._pending_steps else 0
                            is_paused = self.paused
                            loop_on = self.loop_enabled
                            ls = self.loop_start_s
                            le = self.loop_end_s
                            iter_epoch = self.seek_epoch
                            iter_replay = self.is_replay or (self.loop_pass > 0)
                            self._pending_seek_s = None

                        if pending_seek is not None:
                            target_idx = int(round(pending_seek * self.src_fps))
                            if self.total_frames > 0:
                                target_idx = max(0, min(self.total_frames - 1, target_idx))
                            cap.set(cv2.CAP_PROP_POS_FRAMES, target_idx)
                            forced_emit = True
                            forced_pos = target_idx
                        elif pending_step != 0:
                            with self._ctrl_lock:
                                cur_idx = self.current_frame_pos
                            target_idx = cur_idx + pending_step
                            if self.total_frames > 0:
                                target_idx = max(0, min(self.total_frames - 1, target_idx))
                            else:
                                target_idx = max(0, target_idx)
                            cap.set(cv2.CAP_PROP_POS_FRAMES, target_idx)
                            forced_emit = True
                            forced_pos = target_idx
                        elif is_paused:
                            self._stop_event.wait(0.05)
                            continue
                        elif loop_on and ls is not None and le is not None:
                            with self._ctrl_lock:
                                cur_t = self.current_time_s
                            if cur_t >= le:
                                target_idx = int(round(ls * self.src_fps))
                                if self.total_frames > 0:
                                    target_idx = max(0, min(self.total_frames - 1, target_idx))
                                cap.set(cv2.CAP_PROP_POS_FRAMES, target_idx)
                                with self._ctrl_lock:
                                    self.loop_pass += 1
                                    self.seek_epoch += 1
                                    self.is_replay = True
                                    iter_epoch = self.seek_epoch
                                    iter_replay = True
                                self._flush_queue()
                                forced_emit = True
                                forced_pos = target_idx

                    ok, frame = cap.read()
                    if not ok or frame is None:
                        if self.source_type == "file" and self.loop_file:
                            with self._ctrl_lock:
                                restart_s = self.loop_start_s if (self.loop_enabled and self.loop_start_s is not None) else 0.0
                                self.loop_pass += 1
                                self.seek_epoch += 1
                                self.is_replay = True
                            target_idx = int(round(restart_s * self.src_fps))
                            cap.set(cv2.CAP_PROP_POS_FRAMES, max(0, target_idx))
                            ok2, frame2 = cap.read()
                            if ok2 and frame2 is not None:
                                frame = frame2
                                consecutive_failures = 0
                            else:
                                consecutive_failures += 1
                        else:
                            consecutive_failures += 1
                        if consecutive_failures >= 5:
                            self.status = "offline"
                            self.last_error = "Stream read failed; reconnecting"
                            break
                        self._stop_event.wait(0.05)
                        continue

                    consecutive_failures = 0
                    if self.source_type == "webcam" and bool(config_manager.get("system.mirror_webcam", True)):
                        frame = cv2.flip(frame, 1)

                    media_time_s: float | None = None
                    cur_epoch = 0
                    cur_replay = False
                    if self.source_type == "file":
                        if forced_pos is not None:
                            pos_frames = forced_pos
                        else:
                            pos_frames = max(0, int(round(cap.get(cv2.CAP_PROP_POS_FRAMES) or 1)) - 1)
                        media_time_s = pos_frames / max(1e-3, self.src_fps)
                        with self._ctrl_lock:
                            self.current_frame_pos = pos_frames
                            self.current_time_s = media_time_s
                            if media_time_s > self._max_seen_time_s:
                                self._max_seen_time_s = media_time_s
                                # Leaving replay mode only if we reached unseen territory outside loop pass 0
                                if self.loop_pass == 0 and not (self.loop_enabled and self.is_replay):
                                    self.is_replay = False
                            cur_epoch = iter_epoch
                            cur_replay = iter_replay or self.is_replay or (self.loop_pass > 0)

                    now = time.time()
                    self._frame_index += 1
                    self.height, self.width = frame.shape[:2]
                    self.last_frame_time = now
                    fps_frames += 1

                    elapsed_fps = time.monotonic() - fps_counter_t0
                    if elapsed_fps >= 1.0:
                        self.fps = round(fps_frames / elapsed_fps, 2)
                        fps_counter_t0 = time.monotonic()
                        fps_frames = 0

                    with self._ring_lock:
                        self._ring_buffer.append((now, frame.copy()))
                        cutoff = now - self._ring_max_seconds
                        while self._ring_buffer and self._ring_buffer[0][0] < cutoff:
                            self._ring_buffer.popleft()

                    pkt = FramePacket(
                        camera_id=self.camera_id,
                        frame=frame,
                        timestamp=now,
                        frame_index=self._frame_index,
                        fps=self.fps,
                        width=self.width,
                        height=self.height,
                        media_time_s=media_time_s,
                        is_replay=cur_replay,
                        seek_epoch=cur_epoch,
                    )

                    if self.frame_queue.full():
                        try:
                            self.frame_queue.get_nowait()
                        except queue.Empty:
                            pass
                    try:
                        self.frame_queue.put_nowait(pkt)
                    except queue.Full:
                        pass

                    if not forced_emit:
                        spent = time.monotonic() - t_start
                        remain = pace - spent
                        if remain > 0:
                            self._stop_event.wait(remain)
            finally:
                cap.release()

            if not self._stop_event.is_set():
                self.status = "offline"
                self.reconnect_attempts += 1
                self._stop_event.wait(2.0)

        self.status = "offline"
