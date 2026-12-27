"""Fine-tune a custom 7-class YOLO weapon detector saved to ml/models/weapons.pt.

Never replaces ml/models/yolo11n.pt (the person / general CCTV detector).

Target classes (recommended data.yaml names):
  0: handgun
  1: long gun
  2: knife
  3: scissors
  4: bat
  5: stick
  6: axe

Hard negatives (strongly recommended to suppress false alarms):
  Include images of people holding:
    phone, pen, bottle, umbrella, remote, empty hand
  Place them in train/images/ (and val/images/) with EMPTY .txt label files
  in train/labels/ (background-only examples).

Split discipline:
  Keep all frames from the same source video strictly inside the same split
  (train vs val vs test). Never split randomly by frame.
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


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", required=True, help="Path to YOLO data.yaml (must include train, val, and ideally test splits)")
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
        per_class[cname] = {
            "precision": round(float(val.box.p[idx]), 4),
            "recall": round(float(val.box.r[idx]), 4),
            "mAP50": round(float(val.box.ap50[idx]), 4),
            "mAP50_95": round(float(val.box.ap[idx]), 4),
        }

    report = {
        "eval_split": eval_split,
        "epochs": args.epochs,
        "imgsz": args.imgsz,
        "device": args.device,
        "training_seconds": round(elapsed_s, 1),
        "overall": {
            "precision": round(float(val.box.mp), 4),
            "recall": round(float(val.box.mr), 4),
            "mAP50": round(float(val.box.map50), 4),
            "mAP50_95": round(float(val.box.map), 4),
        },
        "per_class": per_class,
        "weights_path": str(out_path),
    }
    report_path = ROOT / "docs" / "weapons_eval.json"
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
