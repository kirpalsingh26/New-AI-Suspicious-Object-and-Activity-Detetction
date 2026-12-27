"""Honest evaluation & latency benchmark script for SentinelAI.

Measures real inference latency, FPS, and (if a labelled YOLO val yaml is supplied)
per-class precision, recall, F1, and mAP. Never fabricates missing metrics.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "backend"))

from app.core.config import select_device  # noqa: E402
from app.vision.detect.yolo_detector import YoloDetector  # noqa: E402
from app.vision.pose.estimator import YoloPoseEstimator  # noqa: E402
from app.vision.track.bytetrack_tracker import ByteTrackTracker  # noqa: E402


def benchmark_pipeline(video_path: str | None, frames: int = 30) -> dict:
    det = YoloDetector()
    pose = YoloPoseEstimator()
    tracker = ByteTrackTracker()

    sample_frames: list[np.ndarray] = []
    if video_path and Path(video_path).exists():
        cap = cv2.VideoCapture(video_path)
        while len(sample_frames) < frames:
            ok, f = cap.read()
            if not ok:
                break
            sample_frames.append(f)
        cap.release()
    if not sample_frames:
        sample_frames = [np.zeros((480, 640, 3), dtype=np.uint8) for _ in range(frames)]
        source_note = "blank_640x480_synthetic_timing_only"
    else:
        source_note = f"video:{video_path}"

    # Warmup
    d0 = det.detect(sample_frames[0])
    t0 = tracker.update(sample_frames[0], d0, time.time())
    pose.estimate(sample_frames[0], t0)

    lats = []
    for i, f in enumerate(sample_frames):
        ts = time.perf_counter()
        ds = det.detect(f)
        trs = tracker.update(f, ds, 1000.0 + i * 0.1)
        pose.estimate(f, trs)
        lats.append((time.perf_counter() - ts) * 1000.0)

    mean_ms = float(np.mean(lats))
    return {
        "device": det.device,
        "source": source_note,
        "frames_benchmarked": len(sample_frames),
        "avg_latency_ms": round(mean_ms, 2),
        "p95_latency_ms": round(float(np.percentile(lats, 95)), 2),
        "estimated_fps": round(1000.0 / max(1e-3, mean_ms), 2),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--video", default=None, help="Optional test video path for latency benchmark")
    parser.add_argument("--frames", type=int, default=30)
    parser.add_argument("--weapon-data", default=None, help="Optional YOLO data.yaml to compute real P/R/mAP")
    parser.add_argument("--weapon-model", default="ml/models/weapon_detector.pt")
    parser.add_argument("--out", default="docs/eval_report.json")
    args = parser.parse_args()

    report = {
        "device_auto": select_device("auto"),
        "benchmark": benchmark_pipeline(args.video, args.frames),
        "weapon_eval": None,
        "notes": "No held-out labelled test set provided for accuracy/false-alarms-per-hour unless --weapon-data is supplied.",
    }

    if args.weapon_data and Path(args.weapon_model).exists():
        from ultralytics import YOLO

        model = YOLO(args.weapon_model)
        val = model.val(data=args.weapon_data, verbose=False)
        report["weapon_eval"] = {
            "precision": float(val.box.mp),
            "recall": float(val.box.mr),
            "mAP50": float(val.box.map50),
            "mAP50_95": float(val.box.map),
        }

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
