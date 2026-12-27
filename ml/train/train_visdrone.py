"""Fine-tune a small YOLO11n model on VisDrone2019-DET and save best weights to ml/models/visdrone.pt.

Never overwrites ml/models/yolo11n.pt (the CCTV/webcam detector).
"""
from __future__ import annotations

import argparse
import json
import shutil
import time
from pathlib import Path

from ultralytics import YOLO

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_DATA = ROOT / "Dataset" / "VisDrone" / "VisDrone.yaml"
DEFAULT_BASE = ROOT / "ml" / "models" / "yolo11n.pt"
DEFAULT_OUT = ROOT / "ml" / "models" / "visdrone.pt"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", default=str(DEFAULT_DATA))
    parser.add_argument("--base", default=str(DEFAULT_BASE))
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--device", default="mps", help="mps | cuda | cpu")
    parser.add_argument("--name", default="visdrone_yolo11n")
    parser.add_argument("--out", default=str(DEFAULT_OUT))
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--patience", type=int, default=15, help="Early stopping patience in epochs")
    parser.add_argument("--save-period", type=int, default=5, help="Save checkpoint every N epochs")
    parser.add_argument("--resume", action="store_true", help="Resume training from last.pt checkpoint")
    parser.add_argument("--checkpoint", default=None, help="Explicit last.pt path when using --resume")
    args = parser.parse_args()

    t0 = time.perf_counter()
    if args.resume:
        ckpt = Path(args.checkpoint) if args.checkpoint else (ROOT / "ml" / "runs" / args.name / "weights" / "last.pt")
        if not ckpt.exists():
            raise SystemExit(f"Checkpoint not found for --resume: {ckpt}")
        model = YOLO(str(ckpt))
        results = model.train(resume=True)
    else:
        model = YOLO(args.base)
        results = model.train(
            data=args.data,
            epochs=args.epochs,
            imgsz=args.imgsz,
            batch=args.batch,
            device=args.device,
            project=str(ROOT / "ml" / "runs"),
            name=args.name,
            workers=args.workers,
            patience=args.patience,
            save_period=args.save_period,
            cos_lr=True,
            close_mosaic=10,
            exist_ok=True,
            plots=True,
        )
    elapsed_s = time.perf_counter() - t0

    save_dir = Path(results.save_dir)
    best = save_dir / "weights" / "best.pt"
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    if best.exists():
        shutil.copy2(best, out_path)
        print(f"Saved VisDrone weights -> {out_path}")

    # Run validation on best weights to report exact real mAP numbers
    eval_model = YOLO(str(out_path if out_path.exists() else best))
    val = eval_model.val(data=args.data, imgsz=args.imgsz, device=args.device, split="val", project=str(ROOT / "ml" / "runs"), name=f"{args.name}_val", exist_ok=True, verbose=False)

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

    summary = {
        "base_model": args.base,
        "epochs": args.epochs,
        "imgsz": args.imgsz,
        "batch": args.batch,
        "device": args.device,
        "training_seconds": round(elapsed_s, 1),
        "val_metrics": {
            "precision": round(float(val.box.mp), 4),
            "recall": round(float(val.box.mr), 4),
            "mAP50": round(float(val.box.map50), 4),
            "mAP50_95": round(float(val.box.map), 4),
        },
        "per_class": per_class,
        "weights_path": str(out_path),
    }

    report_path = ROOT / "docs" / "visdrone_eval.json"
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("\n=== Validation Metrics (Real) ===")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
