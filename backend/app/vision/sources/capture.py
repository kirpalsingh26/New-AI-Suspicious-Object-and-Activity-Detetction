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
from app.vision.sources.discovery import (
    MACOS_PERMISSION_MESSAGE,
    is_macos,
    list_avfoundation_video_devices,
    open_webcam_capture,
    resolve_webcam_index,
)
from app.vision.types import FramePacket

logger = logging.getLogger(__name__)

ALLOWED_SPEEDS = (0.1, 0.25, 0.5, 1.0)


class VideoSourceWorker:
    """Dedicated capture thread with bounded queue (drops oldest frames), auto-reconnect,
    and frame-accurate non-destructive A-B loop / seek / frame-step / playback speed controls.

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
        webcam_name: str = "",
        webcam_unique_id: str = "",
    ) -> None:
        self.camera_id = camera_id
        self.source_type = source_type
        self.source_uri = source_uri
        self.webcam_name = (webcam_name or "").strip()
        self.webcam_unique_id = (webcam_unique_id or "").strip()
        self.active_device_index: int | None = None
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

        # Non-destructive file playback & frame-accurate A-B loop state
        self._ctrl_lock = threading.Lock()
        self.src_fps: float = self.target_fps
        self.total_frames: int = 0
        self.duration_s: float = 0.0
        self.current_frame_pos: int = 0
        self.current_time_s: float = 0.0
        self.paused: bool = False
        self.playback_speed: float = 1.0
        self.loop_enabled: bool = False
        self.loop_start_s: float | None = None
        self.loop_end_s: float | None = None
        self.loop_pass: int = 0
        self.seek_epoch: int = 0
        self.is_replay: bool = False
        self._max_seen_time_s: float = -1.0
        self._pending_seek_s: float | None = None
        self._pending_steps: deque[int] = deque()
        self._held_frame_idx: int | None = None

        self._ring_lock = threading.Lock()
        self._ring_max_seconds = max(6.0, pre_buffer_seconds)
        self._ring_buffer: deque[tuple[float, np.ndarray]] = deque()
        # Latest live frame updated IMMEDIATELY on capture (decoupled from slow AI inference!)
        self.latest_live_frame: np.ndarray | None = None
        self.latest_live_seq: int = 0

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
        self.active_device_index = None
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

    def _frame_idx_for_time(self, sec: float) -> int:
        idx = int(round(max(0.0, sec) * max(1e-3, self.src_fps)))
        if self.total_frames > 0:
            idx = max(0, min(self.total_frames - 1, idx))
        return idx

    def _is_single_frame_locked(self) -> bool:
        if not self.loop_enabled or self.loop_start_s is None or self.loop_end_s is None:
            return False
        s_idx = self._frame_idx_for_time(self.loop_start_s)
        e_idx = self._frame_idx_for_time(self.loop_end_s)
        return e_idx <= s_idx

    def set_paused(self, paused: bool) -> dict[str, Any]:
        with self._ctrl_lock:
            self.paused = bool(paused)
        return self.timeline_state()

    def set_speed(self, speed: float) -> dict[str, Any]:
        val = float(speed)
        nearest = min(ALLOWED_SPEEDS, key=lambda x: abs(x - val))
        with self._ctrl_lock:
            self.playback_speed = nearest
        return self.timeline_state()

    def seek_seconds(self, sec: float) -> dict[str, Any]:
        if self.source_type != "file":
            return self.timeline_state()
        with self._ctrl_lock:
            dur = max(0.0, self.duration_s)
            clamped = max(0.0, min(dur, float(sec))) if dur > 0 else max(0.0, float(sec))
            self._pending_seek_s = clamped
            self._pending_steps.clear()
            self._held_frame_idx = None
            self.seek_epoch += 1
            if clamped <= self._max_seen_time_s - 0.01:
                self.is_replay = True
        self._flush_queue()
        return self.timeline_state()

    def step_frames(self, delta: int) -> dict[str, Any]:
        if self.source_type != "file":
            return self.timeline_state()
        with self._ctrl_lock:
            self.paused = True
            self._pending_steps.append(int(delta))
            self._held_frame_idx = None
            self.seek_epoch += 1
            if delta < 0:
                self.is_replay = True
        self._flush_queue()
        return self.timeline_state()

    def set_ab_loop(self, enabled: bool | None, start_s: float | None, end_s: float | None) -> dict[str, Any]:
        if self.source_type != "file":
            return self.timeline_state()
        with self._ctrl_lock:
            dur = self.duration_s
            if start_s is not None and end_s is not None:
                s = max(0.0, float(start_s))
                e = max(0.0, float(end_s))
                if dur > 0:
                    s = min(s, dur)
                    e = min(e, dur)
                if e < s:
                    raise ValueError("End must be at or after Start.")
                self.loop_start_s = round(s, 4)
                self.loop_end_s = round(e, 4)
            elif start_s is not None:
                s = max(0.0, min(dur, float(start_s))) if dur > 0 else max(0.0, float(start_s))
                self.loop_start_s = round(s, 4)
                if self.loop_end_s is None or self.loop_end_s < s:
                    self.loop_end_s = round(dur if dur > 0 else s, 4)
            elif end_s is not None:
                e = max(0.0, min(dur, float(end_s))) if dur > 0 else max(0.0, float(end_s))
                self.loop_end_s = round(e, 4)
                if self.loop_start_s is None or self.loop_start_s > e:
                    self.loop_start_s = 0.0

            # Auto-enable Loop whenever Start or End is explicitly set and enabled is omitted
            if enabled is None:
                self.loop_enabled = self.loop_start_s is not None and self.loop_end_s is not None
            else:
                self.loop_enabled = bool(enabled and self.loop_start_s is not None and self.loop_end_s is not None)

            self._held_frame_idx = None
            if self.loop_enabled and self.loop_start_s is not None and self.loop_end_s is not None:
                if self._is_single_frame_locked():
                    self._pending_seek_s = self.loop_start_s
                    self.seek_epoch += 1
                    self.is_replay = True
                elif self.current_time_s < self.loop_start_s or self.current_time_s > self.loop_end_s:
                    self._pending_seek_s = self.loop_start_s
                    self.seek_epoch += 1
                    self.is_replay = True
        self._flush_queue()
        return self.timeline_state()

    def clear_ab_loop(self) -> dict[str, Any]:
        with self._ctrl_lock:
            self.loop_enabled = False
            self.loop_start_s = None
            self.loop_end_s = None
            self._held_frame_idx = None
        return self.timeline_state()

    def timeline_state(self) -> dict[str, Any]:
        with self._ctrl_lock:
            return {
                "source_type": self.source_type,
                "supports_seek": self.source_type == "file",
                "duration_s": round(self.duration_s, 4),
                "total_frames": self.total_frames,
                "src_fps": round(self.src_fps, 4),
                "current_frame": self.current_frame_pos,
                "current_time_s": round(self.current_time_s, 4),
                "paused": self.paused,
                "playback_speed": self.playback_speed,
                "loop_enabled": self.loop_enabled,
                "loop_start_s": self.loop_start_s,
                "loop_end_s": self.loop_end_s,
                "single_frame_hold": self._is_single_frame_locked(),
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
            preferred_idx: int | None = None
            try:
                preferred_idx = int(self.source_uri)
            except (TypeError, ValueError):
                preferred_idx = None

            resolved_idx, res_err, perm_denied = resolve_webcam_index(
                preferred_index=preferred_idx,
                expected_name=self.webcam_name,
                expected_unique_id=self.webcam_unique_id,
            )
            if resolved_idx is None:
                self.active_device_index = None
                self.status = "disconnected" if not perm_denied else "offline"
                self.last_error = res_err or "Camera disconnected"
                return None

            uri = int(resolved_idx)
            self.active_device_index = uri
            target_name = self.webcam_name
            if is_macos() and not target_name:
                devs, _denied = list_avfoundation_video_devices()
                match = next((d for d in devs if int(d["index"]) == uri), None)
                if match:
                    target_name = str(match["name"])
            if is_macos() and target_name:
                cap = open_webcam_capture(uri, device_name=target_name)
            else:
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
            self.active_device_index = None
            if self.source_type == "webcam":
                if self.webcam_name or self.webcam_unique_id:
                    self.status = "disconnected"
                    self.last_error = "Camera disconnected"
                else:
                    self.status = "offline"
                    self.last_error = f"Webcam index {self.source_uri} could not be opened. {MACOS_PERMISSION_MESSAGE}"
            elif self.source_type == "rtsp":
                self.last_error = f"RTSP stream could not be opened: {self.source_uri}"
            else:
                self.last_error = f"Failed to open source: {self.source_uri}"
            return None
        return cap

    def _run(self) -> None:
        min_interval = 1.0 / self.target_fps
        backoff = 1.0
        while not self._stop_event.is_set():
            cap = self._open_capture()
            if cap is None:
                if self.source_type == "webcam" and self.last_error == "Camera disconnected":
                    self.status = "disconnected"
                else:
                    self.status = "offline"
                self.reconnect_attempts += 1
                self._stop_event.wait(min(backoff, 5.0) if self.source_type == "webcam" else min(backoff, 10.0))
                backoff = min(backoff * 1.5, 5.0 if self.source_type == "webcam" else 10.0)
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

            base_file_pace = 1.0 / min(self.target_fps, src_fps) if self.source_type == "file" else min_interval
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
                    speed = 1.0

                    if self.source_type == "file":
                        with self._ctrl_lock:
                            pending_seek = self._pending_seek_s
                            pending_step = self._pending_steps.popleft() if self._pending_steps else 0
                            is_paused = self.paused
                            loop_on = self.loop_enabled
                            ls = self.loop_start_s
                            le = self.loop_end_s
                            speed = self.playback_speed
                            single_hold = self._is_single_frame_locked()
                            held_idx = self._held_frame_idx
                            cur_idx = self.current_frame_pos
                            iter_epoch = self.seek_epoch
                            iter_replay = self.is_replay or (self.loop_pass > 0)
                            self._pending_seek_s = None

                        if pending_seek is not None:
                            target_idx = self._frame_idx_for_time(pending_seek)
                            cap.set(cv2.CAP_PROP_POS_FRAMES, target_idx)
                            forced_emit = True
                            forced_pos = target_idx
                            if single_hold:
                                with self._ctrl_lock:
                                    self._held_frame_idx = target_idx
                        elif pending_step != 0:
                            target_idx = max(0, cur_idx + pending_step)
                            if self.total_frames > 0:
                                target_idx = min(self.total_frames - 1, target_idx)
                            cap.set(cv2.CAP_PROP_POS_FRAMES, target_idx)
                            forced_emit = True
                            forced_pos = target_idx
                        elif is_paused:
                            self._stop_event.wait(0.05)
                            continue
                        elif loop_on and single_hold and ls is not None:
                            s_idx = self._frame_idx_for_time(ls)
                            if held_idx == s_idx:
                                # Already holding that single frame still
                                self._stop_event.wait(0.05)
                                continue
                            cap.set(cv2.CAP_PROP_POS_FRAMES, s_idx)
                            with self._ctrl_lock:
                                self._held_frame_idx = s_idx
                                self.is_replay = True
                                iter_replay = True
                            forced_emit = True
                            forced_pos = s_idx
                        elif loop_on and ls is not None and le is not None:
                            s_idx = self._frame_idx_for_time(ls)
                            e_idx = self._frame_idx_for_time(le)
                            if cur_idx >= e_idx or cur_idx < s_idx:
                                cap.set(cv2.CAP_PROP_POS_FRAMES, s_idx)
                                with self._ctrl_lock:
                                    self.loop_pass += 1
                                    self.seek_epoch += 1
                                    self.is_replay = True
                                    iter_epoch = self.seek_epoch
                                    iter_replay = True
                                self._flush_queue()
                                forced_emit = True
                                forced_pos = s_idx

                    ok, frame = cap.read()
                    if not ok or frame is None:
                        if self.source_type == "file" and self.loop_file:
                            with self._ctrl_lock:
                                restart_s = self.loop_start_s if (self.loop_enabled and self.loop_start_s is not None) else 0.0
                                self.loop_pass += 1
                                self.seek_epoch += 1
                                self.is_replay = True
                                iter_epoch = self.seek_epoch
                                iter_replay = True
                            target_idx = self._frame_idx_for_time(restart_s)
                            cap.set(cv2.CAP_PROP_POS_FRAMES, target_idx)
                            ok2, frame2 = cap.read()
                            if ok2 and frame2 is not None:
                                frame = frame2
                                forced_pos = target_idx
                                consecutive_failures = 0
                            else:
                                consecutive_failures += 1
                        else:
                            consecutive_failures += 1
                        if consecutive_failures >= 5:
                            if self.source_type == "webcam":
                                self.status = "disconnected"
                                self.last_error = "Camera disconnected"
                                self.active_device_index = None
                            else:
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
                            cur_epoch = iter_epoch
                            cur_replay = iter_replay or self.is_replay or (self.loop_pass > 0)

                    now = time.time()
                    self._frame_index += 1
                    self.height, self.width = frame.shape[:2]
                    self.last_frame_time = now
                    if self.source_type != "file":
                        self.latest_live_frame = frame
                        self.latest_live_seq += 1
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

                    if self.source_type == "file" and not forced_emit:
                        # Apply backpressure on uploaded videos so frames are not silently skipped
                        while not self._stop_event.is_set():
                            try:
                                self.frame_queue.put(pkt, timeout=0.1)
                                break
                            except queue.Full:
                                continue
                    else:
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
                        pace = base_file_pace / max(0.1, min(1.0, speed)) if self.source_type == "file" else min_interval
                        spent = time.monotonic() - t_start
                        remain = pace - spent
                        if remain > 0:
                            self._stop_event.wait(remain)
            finally:
                cap.release()
                self.active_device_index = None

            if not self._stop_event.is_set():
                if self.source_type == "webcam":
                    self.status = "disconnected"
                    if not self.last_error:
                        self.last_error = "Camera disconnected"
                else:
                    self.status = "offline"
                self.reconnect_attempts += 1
                self._stop_event.wait(2.0)

        self.active_device_index = None
        self.status = "offline"
