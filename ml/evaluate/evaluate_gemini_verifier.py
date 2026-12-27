"""Evaluate Local-Only vs Local + Gemini second-stage verification on labelled video clips.

CSV manifest format (header required):
  video_path,event_type,ground_truth_label   # ground_truth_label: 1 = true event, 0 = false alarm/normal

Never fabricates metrics: requires real labelled clips and GEMINI_API_KEY in .env to run Gemini stage.
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "backend"))

from app.events.verifier.gemini_verifier import GeminiVerifier  # noqa: E402


def _read_frames(path: Path, max_frames: int = 8) -> list[np.ndarray]:
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        return []
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    frames: list[np.ndarray] = []
    if total > max_frames:
        idxs = set(np.linspace(0, total - 1, num=max_frames, dtype=int).tolist())
        i = 0
        while True:
            ok, f = cap.read()
            if not ok:
                break
            if i in idxs:
                frames.append(f)
            i += 1
    else:
        while len(frames) < max_frames:
            ok, f = cap.read()
            if not ok:
                break
            frames.append(f)
    cap.release()
    return frames


def _metrics(preds: list[int], labels: list[int]) -> dict:
    tp = sum(1 for p, y in zip(preds, labels) if p == 1 and y == 1)
    fp = sum(1 for p, y in zip(preds, labels) if p == 1 and y == 0)
    fn = sum(1 for p, y in zip(preds, labels) if p == 0 and y == 1)
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    return {
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "false_alarms": fp,
        "precision": round(precision, 4),
        "recall": round(recall, 4),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", required=True, help="CSV manifest of labelled clips where local detector fired")
    parser.add_argument("--out", default="docs/gemini_eval_report.json")
    args = parser.parse_args()

    manifest_path = Path(args.manifest)
    if not manifest_path.exists():
        raise SystemExit(f"Manifest not found: {manifest_path}")

    verifier = GeminiVerifier()
    labels: list[int] = []
    local_preds: list[int] = []
    combined_preds: list[int] = []
    delays_ms: list[float] = []
    rows_out: list[dict] = []

    with manifest_path.open("r", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            vp = Path(row["video_path"])
            if not vp.is_absolute():
                vp = ROOT / vp
            ev_type = row["event_type"].strip()
            gt = int(row["ground_truth_label"])
            frames = _read_frames(vp, max_frames=6)
            if not frames:
                continue

            t0 = time.perf_counter()
            res = verifier.verify_frames(ev_type, ev_type.replace("_", " ").title(), frames, force=True)
            dt_ms = (time.perf_counter() - t0) * 1000.0
            delays_ms.append(dt_ms)

            # Local alert fired for every row in this manifest
            local_pred = 1
            # Keep alert unless Gemini explicitly rejected (note: production app never auto-deletes)
            combined_pred = 0 if res.get("verdict") == "rejected" else 1

            labels.append(gt)
            local_preds.append(local_pred)
            combined_preds.append(combined_pred)
            rows_out.append({
                "video": str(row["video_path"]),
                "event_type": ev_type,
                "ground_truth": gt,
                "gemini_verdict": res.get("verdict"),
                "delay_ms": round(dt_ms, 1),
                "reason": res.get("reason", ""),
            })

    report = {
        "clips_evaluated": len(labels),
        "local_only": _metrics(local_preds, labels),
        "local_plus_gemini": _metrics(combined_preds, labels),
        "avg_gemini_delay_ms": round(float(np.mean(delays_ms)), 1) if delays_ms else None,
        "p95_gemini_delay_ms": round(float(np.percentile(delays_ms, 95)), 1) if delays_ms else None,
        "details": rows_out,
    }
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
