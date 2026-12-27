"""Phase 6 verification script: benchmark FPS + gun/normal video detections before vs after weapons.pt."""
from __future__ import annotations

import json
import sys
import time
from collections import Counter
from pathlib import Path

import cv2

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "backend"))

from app.services.pipeline import suppress_conflicting_coco_detections
from app.vision.actions.recognizer import ActionRecognizer
from app.vision.detect.yolo_detector import YoloDetector
from app.vision.hands.analyzer import MediaPipeHandAnalyzer
from app.vision.pose.estimator import YoloPoseEstimator
from app.vision.track.bytetrack_tracker import ByteTrackTracker
from app.vision.weapons.detector import WeaponDetector


def run_video(vp: Path, det, pose, hands, weap, act, max_frames: int | None = None) -> dict:
    cap = cv2.VideoCapture(str(vp))
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    limit = min(total, max_frames) if max_frames else total
    fps_vid = float(cap.get(cv2.CAP_PROP_FPS) or 25.0)
    tracker = ByteTrackTracker()
    weap.reset_camera(1, reset_ids=True)

    coco_counts: Counter[str] = Counter()
    weapon_counts: Counter[str] = Counter()
    weapon_max_conf: dict[str, float] = {}
    weapon_alerts: Counter[str] = Counter()
    action_hits = 0

    t0 = time.perf_counter()
    n = 0
    for i in range(limit):
        ok, frame = cap.read()
        if not ok:
            break
        n += 1
        dets = det.detect(frame)
        tracks = tracker.update(frame, dets, i / fps_vid)
        pose.estimate(frame, tracks)
        hands.analyze(frame, tracks, dets)
        ws = weap.detect(frame, dets, tracks, camera_id=1)
        dets, tracks = suppress_conflicting_coco_detections(dets, tracks, ws)
        acts = act.evaluate(1, tracks, i / fps_vid, weapons=ws)
        action_hits += len(acts)
        for d in dets:
            if d.class_name in {"cell phone", "remote", "knife", "scissors", "baseball bat"}:
                coco_counts[d.class_name] += 1
        for w in ws:
            weapon_counts[w.class_name] += 1
            weapon_max_conf[w.class_name] = max(weapon_max_conf.get(w.class_name, 0.0), float(w.confidence))
            if w.consecutive_hits >= weap.frames_required:
                weapon_alerts[w.class_name] += 1
    elapsed = time.perf_counter() - t0
    cap.release()
    weap.reset_camera(1, reset_ids=True)
    return {
        "video": vp.name,
        "frames_processed": n,
        "seconds": round(elapsed, 2),
        "pipeline_fps": round(n / max(1e-6, elapsed), 2),
        "coco_objects_after_override": dict(coco_counts),
        "weapon_frame_hits": dict(weapon_counts),
        "weapon_max_conf": {k: round(v, 3) for k, v in weapon_max_conf.items()},
        "weapon_smoothed_alert_frames": dict(weapon_alerts),
        "action_hits": action_hits,
    }


def main() -> None:
    det = YoloDetector()
    pose = YoloPoseEstimator()
    hands = MediaPipeHandAnalyzer()
    weap = WeaponDetector()
    weap.set_proxy_model(det._model)
    act = ActionRecognizer()

    vids = [
        ROOT / "data" / "uploads" / "618899feab9e4e17870bb8e598d459f4.mp4",
        ROOT / "data" / "uploads" / "9bb3de2558594f2a860a81bbcf4efb58.mp4",
        ROOT / "data" / "uploads" / "f8d235e18f174a49bbb98238d391b753.mp4",
    ]
    results = {
        "weapon_model_health": weap.health().__dict__,
        "action_model_health": act.health().__dict__,
        "videos": [run_video(vp, det, pose, hands, weap, act) for vp in vids if vp.exists()],
    }
    out = ROOT / "docs" / "phase6_video_verify.json"
    out.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
