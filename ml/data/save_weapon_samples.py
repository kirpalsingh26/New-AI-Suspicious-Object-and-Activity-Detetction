"""Render 20 sample images with ground-truth YOLO boxes to docs/weapon_samples/ for visual QA."""
from __future__ import annotations

import random
from pathlib import Path

import cv2
import yaml

ROOT = Path(__file__).resolve().parents[2]
COLORS = [
    (0, 0, 255),    # handgun - red
    (0, 80, 255),   # long_gun - orange-red
    (0, 165, 255),  # knife - orange
    (0, 220, 220),  # scissors - yellow
    (255, 160, 0),  # bat - blue-ish
    (200, 100, 255),# stick_rod - purple
    (0, 200, 0),    # axe - green
]


def main(data_dir: str = "Dataset/weapons_clean", out_dir: str = "docs/weapon_samples", n: int = 20) -> None:
    dpath = ROOT / data_dir
    opath = ROOT / out_dir
    opath.mkdir(parents=True, exist_ok=True)
    meta = yaml.safe_load((dpath / "data.yaml").read_text(encoding="utf-8"))
    names = {int(k): str(v) for k, v in meta["names"].items()}

    candidates = []
    for sp in ("train", "val", "test"):
        img_dir = dpath / sp / "images"
        lbl_dir = dpath / sp / "labels"
        if not img_dir.exists():
            continue
        for img_p in img_dir.iterdir():
            lbl_p = lbl_dir / f"{img_p.stem}.txt"
            if lbl_p.exists() and lbl_p.read_text(encoding="utf-8").strip():
                candidates.append((sp, img_p, lbl_p))

    rng = random.Random(42)
    sample = rng.sample(candidates, min(n, len(candidates)))
    for idx, (sp, img_p, lbl_p) in enumerate(sample):
        im = cv2.imread(str(img_p))
        if im is None:
            continue
        h, w = im.shape[:2]
        for line in lbl_p.read_text(encoding="utf-8").splitlines():
            parts = line.split()
            if len(parts) < 5:
                continue
            cid = int(parts[0])
            xc, yc, bw, bh = map(float, parts[1:5])
            x1 = int((xc - bw / 2) * w)
            y1 = int((yc - bh / 2) * h)
            x2 = int((xc + bw / 2) * w)
            y2 = int((yc + bh / 2) * h)
            col = COLORS[cid % len(COLORS)]
            cv2.rectangle(im, (x1, y1), (x2, y2), col, 2)
            cv2.putText(im, names.get(cid, str(cid)), (x1, max(18, y1 - 4)), cv2.FONT_HERSHEY_SIMPLEX, 0.6, col, 2)
        cv2.imwrite(str(opath / f"sample_{idx:02d}_{sp}.jpg"), im)
    print(f"Saved {len(sample)} boxed inspection images to {opath}")


if __name__ == "__main__":
    main()
