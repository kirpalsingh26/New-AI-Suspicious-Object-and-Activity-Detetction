"""Find likely gunshots in an uploaded video by checking EVERY frame.

A shot = brightness (flash/smoke) jumps within one frame and stays raised
briefly (smoke). One-frame blinks and slow changes (hands moving) are ignored.

Call only for video where a gun is already confirmed: a lamp switching on
would also trigger it.

Usage:  python shot_detector.py video.mp4
"""
import json
import sys
from collections import deque

import cv2
import numpy as np


def detect_shots(path, roi_for_frame=None, min_jump=6.0, hold_s=0.2,
                 hold_ratio=0.3, cooldown_s=0.5):
    """roi_for_frame(i) may return (x1, y1, x2, y2) around the gun, expanded
    to include the muzzle. Without it, the upper 60% of the frame is used."""
    cap = cv2.VideoCapture(path)
    if not cap.isOpened():
        raise ValueError(f"Cannot open video: {path}")
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    hold = max(2, round(hold_s * fps))
    history = deque(maxlen=5)
    pending, shots, last, i = None, [], -1e9, 0

    while True:
        ok, frame = cap.read()
        if not ok:
            break
        h, w = frame.shape[:2]
        roi = roi_for_frame(i) if roi_for_frame else None
        x1, y1, x2, y2 = roi or (0, 0, w, int(h * 0.6))
        level = float(np.mean(cv2.cvtColor(frame[y1:y2, x1:x2],
                                           cv2.COLOR_BGR2GRAY)))
        if pending:
            pending["after"].append(level)
            if len(pending["after"]) >= hold:
                rise = min(pending["after"][:3]) - pending["base"]  # no instant drop
                if rise >= pending["jump"] * hold_ratio:
                    t = pending["frame"] / fps
                    shots.append({"time_s": round(t, 2),
                                  "frame": pending["frame"],
                                  "jump": round(pending["jump"], 1)})
                    last = t
                pending = None
        elif history and level - history[-1] >= min_jump and i / fps - last >= cooldown_s:
            pending = {"frame": i, "base": float(np.median(history)),
                       "jump": level - history[-1], "after": []}
        history.append(level)
        i += 1
    cap.release()
    return shots


if __name__ == "__main__":
    print(json.dumps(detect_shots(sys.argv[1]), indent=2))
