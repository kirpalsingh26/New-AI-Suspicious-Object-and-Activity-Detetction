from __future__ import annotations

import logging
import queue
import threading
import time
from collections import deque
from pathlib import Path

import cv2
import numpy as np

from app.core.config import PROJECT_ROOT, config_manager
from app.vision.types import FramePacket

logger = logging.getLogger(__name__)


class VideoSourceWorker:
    """Dedicated capture thread with bounded queue (drops oldest frames) and auto-reconnect.

    Also keeps a rolling raw-frame ring buffer so evidence clips can save pre-event seconds.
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
            pace = 1.0 / min(self.target_fps, src_fps) if self.source_type == "file" else min_interval
            self.width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
            self.height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)

            fps_counter_t0 = time.monotonic()
            fps_frames = 0
            consecutive_failures = 0

            try:
                while not self._stop_event.is_set():
                    t_start = time.monotonic()
                    ok, frame = cap.read()
                    if not ok or frame is None:
                        if self.source_type == "file" and self.loop_file:
                            cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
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

                    # Save compact copy to ring buffer for pre-event clip extraction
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
                    )

                    # Drop oldest frame if queue is full so live stream never stalls
                    if self.frame_queue.full():
                        try:
                            self.frame_queue.get_nowait()
                        except queue.Empty:
                            pass
                    try:
                        self.frame_queue.put_nowait(pkt)
                    except queue.Full:
                        pass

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
