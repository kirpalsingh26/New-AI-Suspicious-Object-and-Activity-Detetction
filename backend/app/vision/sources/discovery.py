"""Cross-platform camera discovery & stable macOS webcam identity matching.

Guarantees:
- Never assumes index 0 is built-in or index 1 is external (macOS can reorder AVFoundation indices).
- Uses ffmpeg AVFoundation device listing + macOS `system_profiler SPCameraDataType -json`
  for real camera names and stable `spcamera_unique-id` values.
- Filters out virtual screen-capture devices ("Capture screen ...").
- Always releases temporary VideoCapture handles in `finally:`.
- Never steals or re-opens a camera index already actively held by a running pipeline.
- Detects missing macOS Camera permission and returns an actionable message.
- Never saves any live snapshot images to disk.
"""
from __future__ import annotations

import json
import logging
import platform
import re
import subprocess
import threading
from typing import Any

import cv2
import numpy as np

logger = logging.getLogger(__name__)

_MODE_RE = re.compile(r"(\d{3,4})x(\d{3,4})@\[([0-9.]+)\s+([0-9.]+)\]fps")

MACOS_PERMISSION_MESSAGE = (
    "macOS camera permission is missing. Open System Settings → Privacy & Security → Camera, "
    "enable permission for Terminal / VS Code / Python, then restart the backend and click Refresh."
)

_AVF_DEVICE_RE = re.compile(r"\[(\d+)\]\s+(.+)")
_PERM_MARKERS = (
    "not authorized",
    "permission denied",
    "camera access has been denied",
    "tccutil",
    "privacy & security",
)


def is_macos() -> bool:
    return platform.system().lower() == "darwin"


def webcam_backend() -> int:
    return cv2.CAP_AVFOUNDATION if is_macos() else cv2.CAP_ANY


def looks_like_permission_error(text: str) -> bool:
    low = (text or "").lower()
    return any(m in low for m in _PERM_MARKERS)


def list_avfoundation_video_devices() -> tuple[list[dict[str, Any]], bool]:
    """Return ([(index, name), ...], permission_denied) from ffmpeg AVFoundation listing."""
    if not is_macos():
        return [], False
    try:
        import imageio_ffmpeg

        ff = imageio_ffmpeg.get_ffmpeg_exe()
    except Exception:
        ff = "ffmpeg"

    try:
        proc = subprocess.run(
            [ff, "-f", "avfoundation", "-list_devices", "true", "-i", ""],
            capture_output=True,
            text=True,
            timeout=6,
        )
        output = (proc.stderr or "") + "\n" + (proc.stdout or "")
    except Exception as exc:
        logger.debug("ffmpeg AVFoundation list_devices failed: %s", exc)
        return [], False

    perm_denied = looks_like_permission_error(output)
    devices: list[dict[str, Any]] = []
    in_video = False
    for line in output.splitlines():
        if "AVFoundation video devices:" in line:
            in_video = True
            continue
        if "AVFoundation audio devices:" in line:
            break
        if not in_video:
            continue
        m = _AVF_DEVICE_RE.search(line)
        if not m:
            continue
        idx = int(m.group(1))
        name = m.group(2).strip()
        # Skip screen-capture virtual inputs
        if name.lower().startswith("capture screen"):
            continue
        devices.append({"index": idx, "name": name})
    return devices, perm_denied


def list_system_profiler_cameras() -> list[dict[str, str]]:
    """Return macOS hardware camera names and stable unique IDs from system_profiler."""
    if not is_macos():
        return []
    try:
        proc = subprocess.run(
            ["system_profiler", "SPCameraDataType", "-json"],
            capture_output=True,
            text=True,
            timeout=6,
        )
        if proc.returncode != 0 or not (proc.stdout or "").strip():
            return []
        data = json.loads(proc.stdout)
        items = data.get("SPCameraDataType") or []
        out: list[dict[str, str]] = []
        for item in items:
            if not isinstance(item, dict):
                continue
            name = str(item.get("_name") or "").strip()
            uid = str(item.get("spcamera_unique-id") or item.get("spcamera_model-id") or "").strip()
            if name:
                out.append({"name": name, "unique_id": uid})
        return out
    except Exception as exc:
        logger.debug("system_profiler SPCameraDataType failed: %s", exc)
        return []


def _attach_unique_ids(avf_devices: list[dict[str, Any]], sp_devices: list[dict[str, str]]) -> list[dict[str, Any]]:
    """Match AVFoundation device names to system_profiler unique IDs safely (no ordering assumptions)."""
    by_name: dict[str, list[str]] = {}
    for sp in sp_devices:
        key = sp["name"].strip().lower()
        by_name.setdefault(key, []).append(sp["unique_id"])

    used_per_name: dict[str, int] = {}
    result: list[dict[str, Any]] = []
    for d in avf_devices:
        key = d["name"].strip().lower()
        uids = by_name.get(key) or []
        pos = used_per_name.get(key, 0)
        uid = uids[pos] if pos < len(uids) else ""
        if uid:
            used_per_name[key] = pos + 1
        result.append({"index": int(d["index"]), "name": d["name"], "unique_id": uid})
    return result


def _ffmpeg_exe() -> str:
    try:
        import imageio_ffmpeg

        return imageio_ffmpeg.get_ffmpeg_exe()
    except Exception:
        return "ffmpeg"


def probe_avfoundation_best_mode(device_name: str, prefer_max_w: int = 1280) -> tuple[int, int, float]:
    """Query ffmpeg AVFoundation for supported (width, height, fps) modes for an exact camera name."""
    ff = _ffmpeg_exe()
    try:
        proc = subprocess.run(
            [ff, "-f", "avfoundation", "-framerate", "999", "-i", f"{device_name}:none"],
            capture_output=True,
            text=True,
            timeout=5,
        )
        out = (proc.stderr or "") + "\n" + (proc.stdout or "")
    except Exception:
        return 640, 480, 30.0

    modes: list[tuple[int, int, float]] = []
    for m in _MODE_RE.finditer(out):
        w, h = int(m.group(1)), int(m.group(2))
        fps_max = float(m.group(4))
        if w >= 320 and h >= 240 and fps_max >= 5.0:
            modes.append((w, h, min(30.0, fps_max)))
    if not modes:
        return 640, 480, 30.0

    # Prefer highest resolution up to prefer_max_w (keeps CPU smooth & reliable across USB 2.0)
    capped = [md for md in modes if md[0] <= prefer_max_w]
    pool = capped if capped else modes
    pool.sort(key=lambda md: (md[0] * md[1], md[2]), reverse=True)
    return pool[0]


class FFmpegAvfCapture:
    """Zero-lag OpenCV-compatible macOS webcam capture opened by EXACT camera name via ffmpeg.

    A dedicated reader thread continuously drains stdout and keeps ONLY the single newest
    frame (drop-oldest), eliminating OS/pipe buffering lag completely.
    """

    def __init__(self, device_name: str, width: int | None = None, height: int | None = None, fps: float | None = None) -> None:
        self.device_name = device_name
        if width and height and fps:
            self.width, self.height, self.fps = int(width), int(height), float(fps)
        else:
            self.width, self.height, self.fps = probe_avfoundation_best_mode(device_name)
        self._frame_bytes = self.width * self.height * 3
        self._proc: subprocess.Popen[bytes] | None = None
        self._opened = False
        self._stop = False
        self._cond = threading.Condition()
        self._latest_frame: np.ndarray | None = None
        self._frame_seq = 0
        self._last_read_seq = 0
        self._reader_thread: threading.Thread | None = None
        self._start()

    def _start(self) -> None:
        ff = _ffmpeg_exe()
        fps_str = f"{self.fps:.6g}"
        cmd = [
            ff,
            "-loglevel", "error",
            "-fflags", "nobuffer",
            "-flags", "low_delay",
            "-analyzeduration", "0",
            "-probesize", "32",
            "-f", "avfoundation",
            "-framerate", fps_str,
            "-video_size", f"{self.width}x{self.height}",
            "-i", f"{self.device_name}:none",
            "-fps_mode", "passthrough",
            "-f", "rawvideo",
            "-pix_fmt", "bgr24",
            "-",
        ]
        try:
            self._proc = subprocess.Popen(
                cmd,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                bufsize=0,
            )
            self._opened = True
            self._stop = False
            self._reader_thread = threading.Thread(
                target=self._drain_stdout,
                name=f"ffmpeg-avf-{self.device_name[:12]}",
                daemon=True,
            )
            self._reader_thread.start()
        except Exception as exc:
            logger.warning("FFmpegAvfCapture failed starting %s: %s", self.device_name, exc)
            self._proc = None
            self._opened = False

    def _drain_stdout(self) -> None:
        proc = self._proc
        if proc is None or proc.stdout is None:
            return
        need = self._frame_bytes
        buf = bytearray()
        try:
            while not self._stop:
                chunk = proc.stdout.read(min(65536, need - len(buf)))
                if not chunk:
                    break
                buf.extend(chunk)
                if len(buf) >= need:
                    frame = np.frombuffer(buf[:need], dtype=np.uint8).reshape((self.height, self.width, 3)).copy()
                    del buf[:need]
                    with self._cond:
                        # ALWAYS overwrite with newest frame — zero lag accumulation!
                        self._latest_frame = frame
                        self._frame_seq += 1
                        self._cond.notify_all()
        except Exception:
            pass
        finally:
            with self._cond:
                self._opened = False
                self._cond.notify_all()

    def isOpened(self) -> bool:
        return self._opened and self._proc is not None and self._proc.poll() is None

    def get(self, prop: int) -> float:
        if prop == cv2.CAP_PROP_FRAME_WIDTH:
            return float(self.width)
        if prop == cv2.CAP_PROP_FRAME_HEIGHT:
            return float(self.height)
        if prop == cv2.CAP_PROP_FPS:
            return float(self.fps)
        return 0.0

    def set(self, _prop: int, _value: float) -> bool:
        return False

    def read(self) -> tuple[bool, np.ndarray | None]:
        with self._cond:
            if self._frame_seq == self._last_read_seq and self._opened:
                self._cond.wait(timeout=2.0)
            if self._latest_frame is None or self._frame_seq == self._last_read_seq:
                if not self._opened:
                    return False, None
                return False, None
            self._last_read_seq = self._frame_seq
            return True, self._latest_frame

    def release(self) -> None:
        self._stop = True
        self._opened = False
        proc = self._proc
        self._proc = None
        with self._cond:
            self._cond.notify_all()
        if proc is not None:
            try:
                if proc.poll() is None:
                    proc.terminate()
                    try:
                        proc.wait(timeout=1.5)
                    except subprocess.TimeoutExpired:
                        proc.kill()
                        proc.wait(timeout=1.0)
            except Exception:
                pass
            for pipe in (proc.stdout, proc.stderr):
                try:
                    if pipe:
                        pipe.close()
                except Exception:
                    pass
        if self._reader_thread and self._reader_thread.is_alive():
            self._reader_thread.join(timeout=1.0)


def open_webcam_capture(index: int, device_name: str = "") -> Any:
    """Open a local webcam reliably.

    On macOS with a known camera name, ALWAYS opens via FFmpegAvfCapture(device_name)
    so OpenCV's broken AVFoundation index ordering can NEVER open the wrong camera!
    """
    if is_macos() and device_name:
        return FFmpegAvfCapture(device_name)
    return cv2.VideoCapture(int(index), webcam_backend())


def discover_cameras(
    probe_resolution: bool = True,
    active_info_by_index: dict[int, dict[str, Any]] | None = None,
    max_probe_indices: int = 6,
) -> dict[str, Any]:
    """Enumerate available local webcams with index, reliable name, unique_id, and resolution.

    Never steals an active pipeline's camera handle. Always releases probed handles.
    """
    active_map = active_info_by_index or {}
    perm_denied = False
    listed: list[dict[str, Any]] = []

    if is_macos():
        avf_devs, perm_denied = list_avfoundation_video_devices()
        sp_devs = list_system_profiler_cameras()
        listed = _attach_unique_ids(avf_devs, sp_devs)
        # If ffmpeg listing returned nothing (and not denied), fall back to OpenCV index scan
        if not listed and not perm_denied:
            listed = [{"index": i, "name": "", "unique_id": ""} for i in range(max_probe_indices)]
    else:
        listed = [{"index": i, "name": "", "unique_id": ""} for i in range(max_probe_indices)]

    cameras: list[dict[str, Any]] = []
    for item in listed:
        idx = int(item["index"])
        name = str(item.get("name") or "").strip()
        uid = str(item.get("unique_id") or "").strip()

        if idx in active_map:
            info = active_map[idx]
            w = int(info.get("width") or 0)
            h = int(info.get("height") or 0)
            cameras.append({
                "index": idx,
                "name": name or str(info.get("name") or f"Camera {idx}"),
                "unique_id": uid or str(info.get("unique_id") or ""),
                "width": w,
                "height": h,
                "resolution": f"{w}×{h}" if (w > 0 and h > 0) else "In use",
                "available": True,
                "in_use": True,
                "error": "",
            })
            continue

        if not probe_resolution:
            cameras.append({
                "index": idx,
                "name": name or f"Camera {idx}",
                "unique_id": uid,
                "width": 0,
                "height": 0,
                "resolution": "Unknown",
                "available": True,
                "in_use": False,
                "error": "",
            })
            continue

        # On macOS with a real ffmpeg device name, query ffmpeg directly so resolution
        # ALWAYS matches that exact physical camera (never OpenCV's swapped index!).
        if is_macos() and name:
            w, h, _fps = probe_avfoundation_best_mode(name)
            cameras.append({
                "index": idx,
                "name": name,
                "unique_id": uid,
                "width": w,
                "height": h,
                "resolution": f"{w}×{h}",
                "available": not perm_denied,
                "in_use": False,
                "error": MACOS_PERMISSION_MESSAGE if perm_denied else "",
            })
            continue

        cap = None
        w, h = 0, 0
        opened = False
        err = ""
        try:
            cap = cv2.VideoCapture(idx, webcam_backend())
            if cap.isOpened():
                opened = True
                w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
                h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)
                if w <= 0 or h <= 0:
                    ok, fr = cap.read()
                    if ok and fr is not None:
                        h, w = fr.shape[:2]
            else:
                err = "Could not open camera"
                if is_macos() and name:
                    # Named macOS camera failed to open -> likely permission denied or busy
                    perm_denied = True
        except Exception as exc:
            err = str(exc)
            if looks_like_permission_error(err):
                perm_denied = True
        finally:
            if cap is not None:
                cap.release()

        if opened:
            cameras.append({
                "index": idx,
                "name": name or f"Camera {idx}",
                "unique_id": uid,
                "width": w,
                "height": h,
                "resolution": f"{w}×{h}" if (w > 0 and h > 0) else "Unknown",
                "available": True,
                "in_use": False,
                "error": "",
            })
        elif name:
            # Keep named devices visible so user can see why it failed (e.g. permission denied / busy)
            cameras.append({
                "index": idx,
                "name": name,
                "unique_id": uid,
                "width": 0,
                "height": 0,
                "resolution": "Unavailable",
                "available": False,
                "in_use": False,
                "error": MACOS_PERMISSION_MESSAGE if perm_denied else err,
            })

    return {
        "cameras": cameras,
        "permission_denied": perm_denied,
        "permission_message": MACOS_PERMISSION_MESSAGE if perm_denied else "",
        "platform": platform.system().lower(),
    }


def resolve_webcam_index(
    *,
    preferred_index: int | None = None,
    expected_name: str = "",
    expected_unique_id: str = "",
) -> tuple[int | None, str, bool]:
    """Resolve the current OS camera index for a saved webcam identity.

    Returns (resolved_index | None, error_message, permission_denied).
    STRICT RULE: If expected_unique_id or expected_name was recorded and that camera is NOT
    present right now, return (None, "Camera disconnected", False) — NEVER fall back to index 0!
    """
    exp_uid = (expected_unique_id or "").strip()
    exp_name = (expected_name or "").strip().lower()

    # No saved identity (legacy camera row) -> use explicit preferred_index only
    if not exp_uid and not exp_name:
        if preferred_index is None:
            return None, "Camera disconnected", False
        return int(preferred_index), "", False

    if is_macos():
        avf_devs, perm_denied = list_avfoundation_video_devices()
        if perm_denied:
            return None, MACOS_PERMISSION_MESSAGE, True
        sp_devs = list_system_profiler_cameras()
        attached = _attach_unique_ids(avf_devs, sp_devs)

        # 1. Exact hardware unique_id match (survives reordering & identical webcam models)
        if exp_uid:
            for d in attached:
                if d.get("unique_id") and d["unique_id"] == exp_uid:
                    return int(d["index"]), "", False
        # 2. Exact name match (when unique_id unavailable)
        if exp_name:
            for d in attached:
                if d["name"].strip().lower() == exp_name:
                    return int(d["index"]), "", False
        # Chosen camera is NOT connected -> NEVER fall back to built-in camera!
        return None, "Camera disconnected", False

    # Non-macOS fallback: respect preferred_index strictly without switching to another camera
    if preferred_index is None:
        return None, "Camera disconnected", False
    return int(preferred_index), "", False


def capture_preview_jpeg(index: int, device_name: str = "", max_dim: int = 640) -> tuple[bytes | None, str, int]:
    """Capture ONE in-memory JPEG preview frame and immediately release the camera.

    On macOS, resolves `device_name` from `index` via ffmpeg AVFoundation so preview
    ALWAYS displays the exact physical camera selected in the dropdown!
    Saves ZERO snapshots to disk.
    """
    resolved_name = (device_name or "").strip()
    if is_macos() and not resolved_name:
        devs, denied = list_avfoundation_video_devices()
        if denied:
            return None, MACOS_PERMISSION_MESSAGE, 403
        match = next((d for d in devs if int(d["index"]) == int(index)), None)
        if match:
            resolved_name = str(match["name"])
        else:
            return None, f"Camera disconnected (index {index} unavailable).", 404

    cap = None
    try:
        cap = open_webcam_capture(int(index), device_name=resolved_name)
        if not cap.isOpened():
            if is_macos():
                _devs, denied = list_avfoundation_video_devices()
                if denied:
                    return None, MACOS_PERMISSION_MESSAGE, 403
            return None, f"Camera disconnected ({resolved_name or f'index {index}'} unavailable).", 404

        frame = None
        for _ in range(3):
            ok, fr = cap.read()
            if ok and fr is not None and fr.size > 0:
                frame = fr
                if frame.mean() > 5.0:
                    break
        if frame is None:
            return None, (
                MACOS_PERMISSION_MESSAGE
                if is_macos()
                else f"Could not read frame from camera index {index}."
            ), 403 if is_macos() else 503

        h, w = frame.shape[:2]
        scale = min(1.0, max_dim / max(1, max(h, w)))
        if scale < 1.0:
            frame = cv2.resize(frame, (int(w * scale), int(h * scale)))
        ok, buf = cv2.imencode(".jpg", frame, [int(cv2.IMWRITE_JPEG_QUALITY), 80])
        if not ok:
            return None, "Failed encoding preview image.", 500
        return buf.tobytes(), "", 200
    except Exception as exc:
        msg = str(exc)
        if looks_like_permission_error(msg):
            return None, MACOS_PERMISSION_MESSAGE, 403
        return None, f"Preview failed: {type(exc).__name__}", 503
    finally:
        if cap is not None:
            cap.release()
