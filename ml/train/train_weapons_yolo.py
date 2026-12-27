"""Fine-tune YOLO11s 7-class weapon detector saved to ml/models/weapons.pt.

Never replaces ml/models/yolo11n.pt (the person / general CCTV detector).

Exact target classes (data.yaml produced by ml/data/prepare_weapons_dataset.py):
  0: handgun
  1: long_gun
  2: knife
  3: scissors
  4: bat
  5: stick_rod
  6: axe

Features:
  - Uses YOLO11s (yolo11s.pt) on MPS by default.
  - Supports 1-epoch smoke test, full training with early stopping, and --resume.
  - Tunes per-class confidence thresholds on the VALIDATION split (maximizing F1 per class).
  - Evaluates untouched TEST split and writes real per-class P/R/F1/mAP@50/mAP@50-95,
    confusion matrix, and tuned validation thresholds to docs/weapons_eval.json.
"""
from __future__ import annotations

import argparse
import json
import shutil
import time
from pathlib import Path

import numpy as np
from ultralytics import YOLO

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_BASE = "yolo11s.pt"
DEFAULT_OUT = ROOT / "ml" / "models" / "weapons.pt"
TARGET_CLASSES = ["handgun", "long_gun", "knife", "scissors", "bat", "stick_rod", "axe"]


def tune_per_class_thresholds(val_results) -> dict[str, float]:
    """Select confidence threshold per class on validation split by maximizing F1 curve."""
    tuned: dict[str, float] = {}
    names = val_results.names or {}
    curves_results = getattr(val_results.box, "curves_results", None)
    # Ultralytics exposes F1 curve via val.box.f1_curve (shape [nc, 1000]) and val.box.px (len 1000)
    f1_curve = getattr(val_results.box, "f1_curve", None)
    px = getattr(val_results.box, "px", None)
    ap_classes = getattr(val_results.box, "ap_class_index", [])
    if f1_curve is not None and px is not None and len(px) > 0:
        for row_idx, cls_idx in enumerate(ap_classes):
            cname = str(names.get(int(cls_idx), str(cls_idx)))
            if row_idx < f1_curve.shape[0]:
                arr = np.asarray(f1_curve[row_idx], dtype=np.float32)
                best_i = int(np.argmax(arr))
                best_conf = float(px[best_i])
                # Guard against degenerate extreme thresholds
                tuned[cname] = round(max(0.20, min(0.75, best_conf)), 3)
    return tuned


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", required=True, help="Path to YOLO data.yaml (train/val/test splits)")
    parser.add_argument("--base", default=DEFAULT_BASE, help="Base YOLO weights (default yolo11s.pt)")
    parser.add_argument("--epochs", type=int, default=40)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--device", default="mps", help="mps | cuda | cpu")
    parser.add_argument("--patience", type=int, default=12)
    parser.add_argument("--save-period", type=int, default=5)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--name", default="weapons_yolo11s")
    parser.add_argument("--out", default=str(DEFAULT_OUT))
    parser.add_argument("--report", default=str(ROOT / "docs" / "weapons_eval.json"))
    args = parser.parse_args()

    t0 = time.perf_counter()
    if args.resume:
        ckpt = ROOT / "ml" / "runs" / args.name / "weights" / "last.pt"
        if not ckpt.exists():
            raise SystemExit(f"Checkpoint not found: {ckpt}")
        results = YOLO(str(ckpt)).train(resume=True)
    else:
        model = YOLO(args.base)
        results = model.train(
            data=args.data,
            epochs=args.epochs,
            imgsz=args.imgsz,
            batch=args.batch,
            device=args.device,
            patience=args.patience,
            save_period=args.save_period,
            workers=args.workers,
            cos_lr=True,
            close_mosaic=min(10, max(1, args.epochs // 4)),
            project=str(ROOT / "ml" / "runs"),
            name=args.name,
            exist_ok=True,
            plots=True,
        )
    elapsed_s = time.perf_counter() - t0

    best = Path(results.save_dir) / "weights" / "best.pt"
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    if best.exists():
        shutil.copy2(best, out_path)
        print(f"Saved trained weapon detector -> {out_path}")

    eval_model = YOLO(str(out_path if out_path.exists() else best))

    # Step 1: Tune per-class confidence thresholds on VALIDATION split
    val_for_thresh = eval_model.val(data=args.data, imgsz=args.imgsz, device=args.device, split="val", verbose=False)
    tuned_thresholds = tune_per_class_thresholds(val_for_thresh)

    # Step 2: Evaluate strictly on UNTOUCHED TEST split (fallback to val only if missing)
    eval_split = "test"
    try:
        val = eval_model.val(data=args.data, imgsz=args.imgsz, device=args.device, split="test", verbose=False)
    except Exception:
        eval_split = "val"
        val = val_for_thresh

    per_class = {}
    names = val.names or {}
    for idx, cls_idx in enumerate(val.box.ap_class_index):
        cname = str(names.get(int(cls_idx), str(cls_idx)))
        p = float(val.box.p[idx])
        r = float(val.box.r[idx])
        f1 = (2.0 * p * r / (p + r)) if (p + r) > 0 else 0.0
        per_class[cname] = {
            "precision": round(p, 4),
            "recall": round(r, 4),
            "f1": round(f1, 4),
            "mAP50": round(float(val.box.ap50[idx]), 4),
            "mAP50_95": round(float(val.box.ap[idx]), 4),
            "val_threshold": tuned_thresholds.get(cname),
        }

    cm_matrix = None
    cm_labels = None
    if getattr(val, "confusion_matrix", None) is not None and getattr(val.confusion_matrix, "matrix", None) is not None:
        cm_matrix = [[int(x) for x in row] for row in val.confusion_matrix.matrix.tolist()]
        cm_labels = [str(names.get(i, str(i))) for i in range(len(names))] + ["background"]

    overall_p = float(val.box.mp)
    overall_r = float(val.box.mr)
    overall_f1 = (2.0 * overall_p * overall_r / (overall_p + overall_r)) if (overall_p + overall_r) > 0 else 0.0

    trained_classes = [str(names.get(i, str(i))) for i in range(len(names))]
    untrained_classes = [c for c in TARGET_CLASSES if c not in trained_classes]
    report = {
        "base_model": args.base,
        "trained_classes": trained_classes,
        "untrained_classes": untrained_classes,
        "eval_split": eval_split,
        "epochs": args.epochs,
        "imgsz": args.imgsz,
        "batch": args.batch,
        "device": args.device,
        "training_seconds": round(elapsed_s, 1),
        "seconds_per_epoch": round(elapsed_s / max(1, args.epochs), 1),
        "tuned_val_thresholds": tuned_thresholds,
        "overall": {
            "precision": round(overall_p, 4),
            "recall": round(overall_r, 4),
            "f1": round(overall_f1, 4),
            "mAP50": round(float(val.box.map50), 4),
            "mAP50_95": round(float(val.box.map), 4),
        },
        "per_class": per_class,
        "confusion_matrix": {
            "labels": cm_labels,
            "matrix": cm_matrix,
        },
        "weights_path": str(out_path),
    }
    report_path = Path(args.report)
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
