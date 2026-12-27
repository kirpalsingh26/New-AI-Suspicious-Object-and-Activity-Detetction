"""Compare 1-epoch VisDrone YOLO11n training at imgsz=960 (or any imgsz),
capturing exact epoch wall time, peak RSS/MPS memory, and val-only mAP (never touching test-dev).
"""
from __future__ import annotations

import argparse
import json
import resource
import shutil
import time
from pathlib import Path

import torch
from ultralytics import YOLO

ROOT = Path(__file__).resolve().parents[1]
DATA_YAML = ROOT / "Dataset" / "VisDrone" / "VisDrone.yaml"
BASE_MODEL = ROOT / "ml" / "models" / "yolo11n.pt"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--imgsz", type=int, default=960)
    parser.add_argument("--batch", type=int, default=8)
    parser.add_argument("--device", default="mps")
    parser.add_argument("--name", default="visdrone_1ep_960")
    args = parser.parse_args()

    t0 = time.perf_counter()
    model = YOLO(str(BASE_MODEL))
    results = model.train(
        data=str(DATA_YAML),
        epochs=1,
        imgsz=args.imgsz,
        batch=args.batch,
        device=args.device,
        project=str(ROOT / "ml" / "runs"),
        name=args.name,
        exist_ok=True,
        plots=False,
        workers=4,
    )
    train_s = time.perf_counter() - t0

    # Peak memory stats (macOS ru_maxrss is in bytes!)
    rss_mb = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (1024 * 1024)
    mps_alloc_mb = None
    mps_driver_mb = None
    if args.device == "mps" and torch.backends.mps.is_available():
        try:
            mps_alloc_mb = round(torch.mps.current_allocated_memory() / (1024 * 1024), 1)
            mps_driver_mb = round(torch.mps.driver_allocated_memory() / (1024 * 1024), 1)
        except Exception:
            pass

    save_dir = Path(results.save_dir)
    best = save_dir / "weights" / "best.pt"
    eval_model = YOLO(str(best))
    # Strictly val split only; test-dev remains untouched!
    val = eval_model.val(
        data=str(DATA_YAML),
        imgsz=args.imgsz,
        device=args.device,
        split="val",
        project=str(ROOT / "ml" / "runs"),
        name=f"{args.name}_val",
        exist_ok=True,
        verbose=False,
    )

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

    # Check train results.csv for pure epoch time (excluding startup overhead)
    epoch_time_s = round(train_s, 1)
    csv_path = save_dir / "results.csv"
    if csv_path.exists():
        lines = csv_path.read_text(encoding="utf-8").strip().splitlines()
        if len(lines) >= 2:
            headers = [h.strip() for h in lines[0].split(",")]
            vals = [v.strip() for v in lines[1].split(",")]
            if "time" in headers:
                epoch_time_s = round(float(vals[headers.index("time")]), 1)

    report = {
        "imgsz": args.imgsz,
        "batch": args.batch,
        "device": args.device,
        "epochs": 1,
        "total_wall_seconds": round(train_s, 1),
        "epoch_time_seconds": epoch_time_s,
        "peak_rss_mb": round(rss_mb, 1),
        "mps_current_allocated_mb": mps_alloc_mb,
        "mps_driver_allocated_mb": mps_driver_mb,
        "val_metrics": {
            "precision": round(float(val.box.mp), 4),
            "recall": round(float(val.box.mr), 4),
            "mAP50": round(float(val.box.map50), 4),
            "mAP50_95": round(float(val.box.map), 4),
        },
        "per_class": per_class,
        "best_pt": str(best),
    }

    out_json = ROOT / "docs" / f"visdrone_eval_{args.imgsz}.json"
    out_json.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))

    # Promote to ml/models/visdrone.pt only if mAP50-95 beats current visdrone_eval.json
    cur_eval = ROOT / "docs" / "visdrone_eval.json"
    if cur_eval.exists():
        prev = json.loads(cur_eval.read_text(encoding="utf-8"))
        prev_map = float(prev.get("val_metrics", {}).get("mAP50_95", 0.0))
        if report["val_metrics"]["mAP50_95"] > prev_map and best.exists():
            dest = ROOT / "ml" / "models" / "visdrone.pt"
            shutil.copy2(best, dest)
            print(f"Promoted {best} -> {dest} (mAP50-95 {report['val_metrics']['mAP50_95']} > {prev_map})")


if __name__ == "__main__":
    main()
