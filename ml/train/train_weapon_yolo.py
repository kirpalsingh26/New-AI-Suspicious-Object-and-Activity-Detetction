"""Train custom YOLO weapon detector (7 weapon classes + hard negatives).

Expected YOLO dataset layout (data.yaml):
  names: [handgun, long gun, knife, scissors, bat, stick or rod, axe]
Hard negatives (phone, pen, umbrella, bottle, tool, toy) should be included as
images with EMPTY label files (background) or ignored classes to suppress false alarms.

Keep frames from the same video strictly in the same split (train vs val vs test).
"""
from __future__ import annotations

import argparse
import shutil
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", required=True, help="Path to YOLO data.yaml")
    parser.add_argument("--base", default="yolo11s.pt", help="Pretrained base weights")
    parser.add_argument("--epochs", type=int, default=60)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--device", default="mps", help="mps | cuda | cpu")
    parser.add_argument("--out", default="ml/models/weapon_detector.pt")
    args = parser.parse_args()

    from ultralytics import YOLO

    model = YOLO(args.base)
    results = model.train(
        data=args.data,
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=args.batch,
        device=args.device,
        project="ml/runs",
        name="weapon_yolo",
        patience=15,
    )
    best = Path(results.save_dir) / "weights" / "best.pt"
    if best.exists():
        out_path = Path(args.out)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(best, out_path)
        print(f"Saved trained weapon detector to {out_path}")
    else:
        print("Training finished but best.pt was not found.")


if __name__ == "__main__":
    main()
