"""Download VisDrone2019-DET (train, val, test-dev) into Dataset/VisDrone,
convert annotations to YOLO format, and draw verification boxes on 20 sample images.
"""
from __future__ import annotations

import random
import shutil
from pathlib import Path

import cv2
from PIL import Image
from ultralytics.utils import ASSETS_URL, TQDM
from ultralytics.utils.downloads import download

ROOT = Path(__file__).resolve().parents[1]
DATASET_DIR = ROOT / "Dataset" / "VisDrone"
SAMPLES_DIR = ROOT / "docs" / "visdrone_samples"

CLASSES = [
    "pedestrian",       # 0 (orig 1)
    "people",           # 1 (orig 2)
    "bicycle",          # 2 (orig 3)
    "car",              # 3 (orig 4)
    "van",              # 4 (orig 5)
    "truck",            # 5 (orig 6)
    "tricycle",         # 6 (orig 7)
    "awning-tricycle",  # 7 (orig 8)
    "bus",              # 8 (orig 9)
    "motor",            # 9 (orig 10)
]

COLORS = [
    (0, 255, 128), (0, 220, 255), (255, 200, 0), (255, 100, 60), (255, 0, 180),
    (180, 80, 255), (80, 180, 255), (0, 165, 255), (50, 255, 255), (200, 255, 80),
]


def convert_split(base_dir: Path, source_name: str, split: str) -> tuple[int, int, int]:
    source_dir = base_dir / source_name
    images_dir = base_dir / "images" / split
    labels_dir = base_dir / "labels" / split
    images_dir.mkdir(parents=True, exist_ok=True)
    labels_dir.mkdir(parents=True, exist_ok=True)

    src_imgs = source_dir / "images"
    if src_imgs.exists():
        for img in src_imgs.glob("*.jpg"):
            target = images_dir / img.name
            if not target.exists():
                img.rename(target)

    ann_dir = source_dir / "annotations"
    converted_files = 0
    total_boxes = 0
    skipped_boxes = 0

    if ann_dir.exists():
        for f in TQDM(sorted(ann_dir.glob("*.txt")), desc=f"Converting {split}"):
            img_path = images_dir / f.with_suffix(".jpg").name
            if not img_path.exists():
                continue
            with Image.open(img_path) as img:
                iw, ih = img.width, img.height
            dw, dh = 1.0 / iw, 1.0 / ih

            lines: list[str] = []
            for raw in f.read_text(encoding="utf-8").strip().splitlines():
                row = [x.strip() for x in raw.split(",") if x.strip() != ""]
                if len(row) < 6:
                    skipped_boxes += 1
                    continue
                score = row[4]
                orig_cls = int(row[5])
                # Skip ignored regions (score == 0) and non-target categories (0=ignored, 11=others)
                if score == "0" or orig_cls < 1 or orig_cls > 10:
                    skipped_boxes += 1
                    continue
                x, y, w, h = map(float, row[:4])
                x1 = max(0.0, min(float(iw), x))
                y1 = max(0.0, min(float(ih), y))
                x2 = max(0.0, min(float(iw), x + w))
                y2 = max(0.0, min(float(ih), y + h))
                bw, bh = x2 - x1, y2 - y1
                if bw <= 1.0 or bh <= 1.0:
                    skipped_boxes += 1
                    continue
                cls_id = orig_cls - 1
                xc = (x1 + bw * 0.5) * dw
                yc = (y1 + bh * 0.5) * dh
                wn = bw * dw
                hn = bh * dh
                lines.append(f"{cls_id} {xc:.6f} {yc:.6f} {wn:.6f} {hn:.6f}\n")
                total_boxes += 1

            (labels_dir / f.name).write_text("".join(lines), encoding="utf-8")
            converted_files += 1

    # Remove extracted raw folder after conversion to save disk space
    if source_dir.exists() and any(images_dir.glob("*.jpg")):
        shutil.rmtree(source_dir)

    img_count = len(list(images_dir.glob("*.jpg")))
    return img_count, converted_files, total_boxes


def write_yaml(base_dir: Path) -> Path:
    yaml_path = base_dir / "VisDrone.yaml"
    lines = [
        f"path: {base_dir.resolve()}",
        "train: images/train",
        "val: images/val",
        "test: images/test",
        "",
        "names:",
    ]
    for i, name in enumerate(CLASSES):
        lines.append(f"  {i}: {name}")
    yaml_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return yaml_path


def render_verification_samples(base_dir: Path, count: int = 20) -> list[Path]:
    SAMPLES_DIR.mkdir(parents=True, exist_ok=True)
    # Remove stale samples
    for old in SAMPLES_DIR.glob("*.jpg"):
        old.unlink()

    train_imgs = sorted((base_dir / "images" / "train").glob("*.jpg"))
    val_imgs = sorted((base_dir / "images" / "val").glob("*.jpg"))
    rng = random.Random(42)
    chosen = rng.sample(train_imgs, min(14, len(train_imgs))) + rng.sample(val_imgs, min(6, len(val_imgs)))
    chosen = chosen[:count]

    saved: list[Path] = []
    for idx, img_path in enumerate(chosen, start=1):
        split = img_path.parent.name
        lbl_path = base_dir / "labels" / split / img_path.with_suffix(".txt").name
        img = cv2.imread(str(img_path))
        if img is None:
            continue
        h, w = img.shape[:2]
        n_boxes = 0
        if lbl_path.exists():
            for line in lbl_path.read_text(encoding="utf-8").strip().splitlines():
                parts = line.split()
                if len(parts) != 5:
                    continue
                cls_id = int(parts[0])
                xc, yc, bw, bh = map(float, parts[1:])
                x1 = int((xc - bw / 2) * w)
                y1 = int((yc - bh / 2) * h)
                x2 = int((xc + bw / 2) * w)
                y2 = int((yc + bh / 2) * h)
                color = COLORS[cls_id % len(COLORS)]
                cv2.rectangle(img, (x1, y1), (x2, y2), color, 2)
                label = CLASSES[cls_id] if 0 <= cls_id < len(CLASSES) else str(cls_id)
                cv2.putText(img, label, (x1, max(12, y1 - 3)), cv2.FONT_HERSHEY_SIMPLEX, 0.4, color, 1, cv2.LINE_AA)
                n_boxes += 1
        cv2.putText(img, f"{split}: {img_path.name} ({n_boxes} boxes)", (10, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 0, 0), 3, cv2.LINE_AA)
        cv2.putText(img, f"{split}: {img_path.name} ({n_boxes} boxes)", (10, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 255, 255), 1, cv2.LINE_AA)
        out_p = SAMPLES_DIR / f"sample_{idx:02d}_{split}.jpg"
        cv2.imwrite(str(out_p), img, [int(cv2.IMWRITE_JPEG_QUALITY), 88])
        saved.append(out_p)
    return saved


def main() -> None:
    DATASET_DIR.mkdir(parents=True, exist_ok=True)
    splits = {
        "VisDrone2019-DET-train": "train",
        "VisDrone2019-DET-val": "val",
        "VisDrone2019-DET-test-dev": "test",
    }

    # Download only missing splits
    missing_urls = []
    for folder, split in splits.items():
        if not (DATASET_DIR / "images" / split).exists() or not any((DATASET_DIR / "images" / split).glob("*.jpg")):
            if not (DATASET_DIR / folder).exists():
                missing_urls.append(f"{ASSETS_URL}/{folder}.zip")

    if missing_urls:
        print(f"Downloading {len(missing_urls)} archives to {DATASET_DIR}...")
        download(missing_urls, dir=DATASET_DIR, threads=3)
    else:
        print("All VisDrone2019-DET splits already present.")

    print("\n=== Conversion Summary ===")
    for folder, split in splits.items():
        if (DATASET_DIR / folder).exists():
            imgs, ann_files, boxes = convert_split(DATASET_DIR, folder, split)
            print(f"{split:5s}: {imgs} images | {ann_files} label files | {boxes} valid boxes")
        else:
            imgs = len(list((DATASET_DIR / "images" / split).glob("*.jpg")))
            lbls = len(list((DATASET_DIR / "labels" / split).glob("*.txt")))
            print(f"{split:5s}: already converted ({imgs} images, {lbls} label files)")

    yp = write_yaml(DATASET_DIR)
    print(f"\nWrote YOLO config: {yp}")

    samples = render_verification_samples(DATASET_DIR, 20)
    print(f"Saved {len(samples)} verification images to {SAMPLES_DIR}")


if __name__ == "__main__":
    main()
