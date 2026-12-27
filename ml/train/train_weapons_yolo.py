"""Fine-tune a custom 6-class YOLO weapon detector saved to ml/models/weapons.pt.

Never replaces ml/models/yolo11n.pt (the person / general CCTV detector).

Exact target classes (data.yaml produced by ml/data/prepare_weapons_dataset.py):
  0: handgun
  1: long_gun
  2: knife
  3: scissors
  4: bat
  5: axe

Hard negatives (empty .txt label files included in train/val/test):
  phone, remote, pen, bottle, umbrella, tool, empty hand

Split discipline:
  Split strictly by source video/prefix so test data is unseen.
  Real per-class precision, recall, F1, mAP50, mAP50-95, and confusion matrix
  are written to docs/weapons_eval.json.
"""
from __future__ import annotations

import argparse
import json
import shutil
import time
from pathlib import Path

from ultralytics import YOLO

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_BASE = ROOT / "ml" / "models" / "yolo11n.pt"
DEFAULT_OUT = ROOT / "ml" / "models" / "weapons.pt"
TARGET_CLASSES = ["handgun", "long_gun", "knife", "scissors", "bat", "axe"]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", required=True, help="Path to YOLO data.yaml (train/val/test splits)")
    parser.add_argument("--base", default=str(DEFAULT_BASE), help="Pretrained base weights (kept untouched)")
    parser.add_argument("--epochs", type=int, default=60)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--device", default="mps", help="mps | cuda | cpu")
    parser.add_argument("--patience", type=int, default=15)
    parser.add_argument("--save-period", type=int, default=5)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--name", default="weapons_yolo11n")
    parser.add_argument("--out", default=str(DEFAULT_OUT))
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
            cos_lr=True,
            close_mosaic=10,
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

    # Evaluate on held-out test split (fallback to val only if data.yaml has no test key)
    eval_model = YOLO(str(out_path if out_path.exists() else best))
    eval_split = "test"
    try:
        val = eval_model.val(data=args.data, imgsz=args.imgsz, device=args.device, split="test", verbose=False)
    except Exception:
        eval_split = "val"
        val = eval_model.val(data=args.data, imgsz=args.imgsz, device=args.device, split="val", verbose=False)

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
        }

    cm_matrix = None
    cm_labels = None
    if getattr(val, "confusion_matrix", None) is not None and getattr(val.confusion_matrix, "matrix", None) is not None:
        cm_matrix = [[int(x) for x in row] for row in val.confusion_matrix.matrix.tolist()]
        cm_labels = [str(names.get(i, str(i))) for i in range(len(names))] + ["background"]

    overall_p = float(val.box.mp)
    overall_r = float(val.box.mr)
    overall_f1 = (2.0 * overall_p * overall_r / (overall_p + overall_r)) if (overall_p + overall_r) > 0 else 0.0

    report = {
        "target_classes": TARGET_CLASSES,
        "eval_split": eval_split,
        "epochs": args.epochs,
        "imgsz": args.imgsz,
        "device": args.device,
        "training_seconds": round(elapsed_s, 1),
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
    report_path = ROOT / "docs" / "weapons_eval.json"
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
