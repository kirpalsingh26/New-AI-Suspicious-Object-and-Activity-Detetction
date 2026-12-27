"""Build the clean, globally deduplicated, CC BY 4.0 6-class weapon dataset from Roboflow + COCO val2017.

Classes (7 canonical classes; stick_rod has 0 licensed images in these sources):
  0: handgun
  1: long_gun
  2: knife
  3: scissors
  4: bat
  5: stick_rod
  6: axe

Strict quality controls:
  - Per-source explicit class mapping (drops Gunmen, person, knife_attacker, Missile, Tank, rpg, blunt object).
  - Deduplicates Roboflow augmentation siblings by base filename prefix (before .rf.<hash>) AND
    global SHA-256 + 8x8 perceptual ahash (Hamming <= 3) so zero leakage occurs between train/val/test.
  - Preserves hard-negative background images (empty .txt labels) from COCO val2017 (cell phone, remote, bottle, umbrella).
  - Drops corrupt/out-of-range/tiny bounding boxes.
  - Saves boxed visual QA samples per class to docs/weapon_samples_v2/ for manual inspection BEFORE training.
"""
from __future__ import annotations

import hashlib
import json
import random
import re
import shutil
from collections import Counter, defaultdict
from pathlib import Path

import cv2
import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[2]
RAW = ROOT / "Dataset" / "weapons_raw"
OUT = ROOT / "Dataset" / "weapons_rf_clean"
SAMPLES_DIR = ROOT / "docs" / "weapon_samples_v2"

CLASSES = ["handgun", "long_gun", "knife", "scissors", "bat", "stick_rod", "axe"]
C2ID = {c: i for i, c in enumerate(CLASSES)}
CLASS_ALIASES = {
    "gun": "handgun",
    "pistol": "handgun",
    "handgun": "handgun",
    "rifle": "long_gun",
    "shotgun": "long_gun",
    "long gun": "long_gun",
    "long_gun": "long_gun",
    "bat": "bat",
    "baseball bat": "bat",
    "baseball_bat": "bat",
    "club": "bat",
    "stick": "stick_rod",
    "rod": "stick_rod",
    "stick or rod": "stick_rod",
    "stick_rod": "stick_rod",
}
COLORS = [
    (0, 0, 255),      # handgun - red
    (0, 100, 255),    # long_gun - orange-red
    (0, 190, 255),    # knife - amber
    (0, 230, 230),    # scissors - yellow
    (255, 160, 0),    # bat - blue
    (160, 80, 200),   # stick_rod - purple
    (60, 200, 60),    # axe - green
]

# Explicit per-source verified CC BY 4.0 mappings
SOURCE_CONFIGS = [
    {
        "name": "weapon-detect-qbsiw/yolo-weapon-detection (v9)",
        "license": "CC BY 4.0",
        "dir": RAW / "rf_weapon_qbsiw",
        "map": {
            "pistol": "handgun",
            "rifle": "long_gun",
            "shot-gun": "long_gun",
            "submachine-gun": "long_gun",
            "knife": "knife",
        },
        "dedup_rf_prefix": True,
    },
    {
        "name": "weopon-detection/weapon-detection-using-yolov8 (v1)",
        "license": "CC BY 4.0",
        "dir": RAW / "rf_weapon_yolov8",
        "map": {
            "handgun": "handgun",
            "rifle": "long_gun",
            "shotgun": "long_gun",
            "knife": "knife",
            "sword": "knife",
        },
        "dedup_rf_prefix": True,
    },
    {
        "name": "yolo-otbw9/weapon-detection-o4mdd (v11)",
        "license": "CC BY 4.0",
        "dir": RAW / "rf_weapon_otbw9",
        "map": {
            "beretta": "handgun",
            "caracal": "handgun",
            "charterarmsbulldog": "handgun",
            "scarh": "long_gun",
            "fnp90": "long_gun",
            "m14": "long_gun",
            "ump": "long_gun",
            "dagger": "knife",
            "battleaxe": "axe",
        },
        "dedup_rf_prefix": True,
    },
    {
        "name": "dataset-pizme/baseball-bat (v1)",
        "license": "CC BY 4.0",
        "dir": RAW / "rf_baseball_bat",
        "map": {
            "0": "bat",
        },
        "dedup_rf_prefix": True,
    },
    {
        "name": "MS COCO val2017 (positives: knife/scissors/bat)",
        "license": "CC BY 4.0 (annotations)",
        "dir": RAW / "yolo_coco_weapons",
        "map": {
            "knife": "knife",
            "scissors": "scissors",
            "baseball bat": "bat",
        },
        "dedup_rf_prefix": False,
    },
]


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for ch in iter(lambda: f.read(65536), b""):
            h.update(ch)
    return h.hexdigest()


def ahash_bits(p: Path) -> np.ndarray | None:
    im = cv2.imread(str(p), cv2.IMREAD_GRAYSCALE)
    if im is None or im.size == 0:
        return None
    sm = cv2.resize(im, (8, 8), interpolation=cv2.INTER_AREA).astype(np.float32)
    return (sm >= float(sm.mean())).flatten().astype(np.uint8)


def strip_rf_aug(stem: str) -> str:
    return re.sub(r"\.rf\.[0-9a-fA-F]+$", "", stem)


def load_names(src_dir: Path) -> dict[int, str]:
    yp = src_dir / "data.yaml"
    if not yp.exists():
        return {}
    data = yaml.safe_load(yp.read_text(encoding="utf-8")) or {}
    names = data.get("names") or {}
    if isinstance(names, list):
        return {i: str(n) for i, n in enumerate(names)}
    return {int(k): str(v) for k, v in names.items()}


def find_label(img_p: Path) -> Path | None:
    parts = list(img_p.parts)
    if "images" in parts:
        idx = len(parts) - 1 - parts[::-1].index("images")
        parts[idx] = "labels"
        c = Path(*parts).with_suffix(".txt")
        if c.exists():
            return c
    sib = img_p.with_suffix(".txt")
    return sib if sib.exists() else None


def clean_yolo_lines(lbl_p: Path | None, src_names: dict[int, str], cmap: dict[str, str]) -> tuple[list[str], str]:
    if lbl_p is None or not lbl_p.exists():
        return [], "missing_label"
    txt = lbl_p.read_text(encoding="utf-8", errors="ignore").strip()
    if not txt:
        return [], "empty"
    out: list[str] = []
    saw_unmapped = False
    saw_invalid = False
    for line in txt.splitlines():
        parts = line.split()
        if len(parts) < 5:
            saw_invalid = True
            continue
        try:
            cid = int(float(parts[0]))
            xc, yc, w, h = map(float, parts[1:5])
        except ValueError:
            saw_invalid = True
            continue
        raw_name = src_names.get(cid, str(cid)).strip().lower()
        target = cmap.get(raw_name) or CLASS_ALIASES.get(raw_name)
        if target is None:
            saw_unmapped = True
            continue
        if not (0.0 <= xc <= 1.0 and 0.0 <= yc <= 1.0 and 0.01 <= w <= 1.0 and 0.01 <= h <= 1.0):
            saw_invalid = True
            continue
        if w * h < 0.0002:
            saw_invalid = True
            continue
        x1, y1 = max(0.0, xc - w / 2), max(0.0, yc - h / 2)
        x2, y2 = min(1.0, xc + w / 2), min(1.0, yc + h / 2)
        cw, ch = x2 - x1, y2 - y1
        if cw < 0.01 or ch < 0.01:
            saw_invalid = True
            continue
        out.append(f"{C2ID[target]} {x1 + cw/2:.6f} {y1 + ch/2:.6f} {cw:.6f} {ch:.6f}")
    if out:
        return out, "ok"
    return [], ("unmapped_only" if saw_unmapped else ("invalid_only" if saw_invalid else "empty"))


def main() -> None:
    seen_sha: set[str] = set()
    seen_rf_base: set[tuple[str, str]] = set()
    seen_bits: list[np.ndarray] = []
    seen_arr: np.ndarray | None = None
    drops: Counter[str] = Counter()
    records: list[dict] = []

    def is_near_dup(bits: np.ndarray) -> bool:
        nonlocal seen_arr
        if not seen_bits:
            return False
        if seen_arr is None or len(seen_bits) - seen_arr.shape[0] >= 512:
            seen_arr = np.vstack(seen_bits)
        if int(np.count_nonzero(seen_arr != bits, axis=1).min()) <= 3:
            return True
        tail = seen_bits[seen_arr.shape[0] :]
        if tail and int(np.count_nonzero(np.vstack(tail) != bits, axis=1).min()) <= 3:
            return True
        return False

    for sc in SOURCE_CONFIGS:
        sdir: Path = sc["dir"]
        if not sdir.exists():
            continue
        src_names = load_names(sdir)
        imgs = sorted(p for p in sdir.rglob("*") if p.is_file() and p.suffix.lower() in {".jpg", ".jpeg", ".png", ".webp"})
        print(f"Scanning {sc['name']}: {len(imgs)} raw files...", flush=True)
        kept_src = 0
        for img_p in imgs:
            base_stem = strip_rf_aug(img_p.stem)
            if sc["dedup_rf_prefix"]:
                key_rf = (sc["name"], base_stem)
                if key_rf in seen_rf_base:
                    drops["dup_rf_aug_sibling"] += 1
                    continue
            lbl_p = find_label(img_p)
            lines, status = clean_yolo_lines(lbl_p, src_names, sc["map"])
            if status != "ok":
                drops[status] += 1
                continue
            sha = sha256_file(img_p)
            if sha in seen_sha:
                drops["dup_sha256"] += 1
                continue
            bits = ahash_bits(img_p)
            if bits is None:
                drops["unreadable"] += 1
                continue
            if is_near_dup(bits):
                drops["dup_ahash_near"] += 1
                continue

            seen_sha.add(sha)
            seen_bits.append(bits)
            if sc["dedup_rf_prefix"]:
                seen_rf_base.add((sc["name"], base_stem))

            grp = f"{sc['name']}::{base_stem}"
            hv = int(hashlib.md5(grp.encode("utf-8")).hexdigest(), 16) % 100
            split = "train" if hv < 70 else ("val" if hv < 85 else "test")
            records.append({
                "img": img_p,
                "lines": lines,
                "source": sc["name"],
                "license": sc["license"],
                "split": split,
                "is_hn": False,
                "sha12": sha[:12],
            })
            kept_src += 1
        print(f"  -> kept {kept_src} unique labelled images from {sc['name']}", flush=True)

    # Hard negatives from COCO val2017 (cell phone, remote, bottle, umbrella)
    hn_dir = RAW / "hard_neg_coco"
    if hn_dir.exists():
        hn_kept = 0
        for img_p in sorted(hn_dir.iterdir()):
            if img_p.suffix.lower() not in {".jpg", ".jpeg", ".png"}:
                continue
            sha = sha256_file(img_p)
            if sha in seen_sha:
                drops["dup_sha256"] += 1
                continue
            bits = ahash_bits(img_p)
            if bits is None:
                continue
            if is_near_dup(bits):
                drops["dup_ahash_near"] += 1
                continue
            seen_sha.add(sha)
            seen_bits.append(bits)
            hv = int(hashlib.md5(img_p.stem.encode("utf-8")).hexdigest(), 16) % 100
            split = "train" if hv < 70 else ("val" if hv < 85 else "test")
            records.append({
                "img": img_p,
                "lines": [],
                "source": "MS COCO val2017 (hard neg: phone/remote/bottle/umbrella)",
                "license": "CC BY 4.0 (annotations)",
                "split": split,
                "is_hn": True,
                "sha12": sha[:12],
            })
            hn_kept += 1
        print(f"  -> kept {hn_kept} unique hard negatives from COCO val2017", flush=True)

    # Write clean dataset
    if OUT.exists():
        shutil.rmtree(OUT)
    for sp in ("train", "val", "test"):
        (OUT / sp / "images").mkdir(parents=True, exist_ok=True)
        (OUT / sp / "labels").mkdir(parents=True, exist_ok=True)

    split_imgs: Counter[str] = Counter()
    split_hn: Counter[str] = Counter()
    cls_imgs_total: Counter[str] = Counter()
    cls_boxes_total: Counter[str] = Counter()
    cls_imgs_by_split = {sp: Counter() for sp in ("train", "val", "test")}
    cls_boxes_by_split = {sp: Counter() for sp in ("train", "val", "test")}
    src_class_imgs: dict[str, Counter[str]] = defaultdict(Counter)
    src_totals: Counter[str] = Counter()
    src_license: dict[str, str] = {}
    samples_by_class: dict[str, list[tuple[Path, list[str]]]] = defaultdict(list)

    for r in records:
        sp = r["split"]
        dst_stem = f"{r['sha12']}_{re.sub(r'[^a-zA-Z0-9_-]', '_', r['img'].stem)[:36]}"
        dst_img = OUT / sp / "images" / f"{dst_stem}{r['img'].suffix.lower()}"
        dst_lbl = OUT / sp / "labels" / f"{dst_stem}.txt"
        shutil.copy2(r["img"], dst_img)
        dst_lbl.write_text("\n".join(r["lines"]) + ("\n" if r["lines"] else ""), encoding="utf-8")

        split_imgs[sp] += 1
        src_totals[r["source"]] += 1
        src_license[r["source"]] = r["license"]
        if r["is_hn"]:
            split_hn[sp] += 1
            src_class_imgs[r["source"]]["hard_negative"] += 1
            continue

        seen_c: set[str] = set()
        for line in r["lines"]:
            cn = CLASSES[int(line.split()[0])]
            cls_boxes_total[cn] += 1
            cls_boxes_by_split[sp][cn] += 1
            seen_c.add(cn)
        for cn in seen_c:
            cls_imgs_total[cn] += 1
            cls_imgs_by_split[sp][cn] += 1
            src_class_imgs[r["source"]][cn] += 1
            if len(samples_by_class[cn]) < 40:
                samples_by_class[cn].append((dst_img, r["lines"]))

    data_yaml = {
        "path": str(OUT.resolve()),
        "train": "train/images",
        "val": "val/images",
        "test": "test/images",
        "nc": len(CLASSES),
        "names": {i: c for i, c in enumerate(CLASSES)},
    }
    (OUT / "data.yaml").write_text(yaml.safe_dump(data_yaml, sort_keys=False), encoding="utf-8")

    # Render boxed sample inspection grid (2 samples per class, 6x2 grid -> 12 boxed images)
    if SAMPLES_DIR.exists():
        shutil.rmtree(SAMPLES_DIR)
    SAMPLES_DIR.mkdir(parents=True, exist_ok=True)
    rng = random.Random(7)
    tiles = []
    for cn in CLASSES:
        pool = samples_by_class.get(cn, [])
        picked = rng.sample(pool, min(2, len(pool)))
        for idx, (img_p, lines) in enumerate(picked):
            im = cv2.imread(str(img_p))
            if im is None:
                continue
            h, w = im.shape[:2]
            for line in lines:
                cid = int(line.split()[0])
                xc, yc, bw, bh = map(float, line.split()[1:5])
                x1, y1 = int((xc - bw / 2) * w), int((yc - bh / 2) * h)
                x2, y2 = int((xc + bw / 2) * w), int((yc + bh / 2) * h)
                col = COLORS[cid % len(COLORS)]
                cv2.rectangle(im, (x1, y1), (x2, y2), col, max(2, min(w, h) // 180))
                cv2.putText(im, CLASSES[cid], (x1, max(20, y1 - 5)), cv2.FONT_HERSHEY_SIMPLEX, 0.7, col, 2)
            cv2.imwrite(str(SAMPLES_DIR / f"{cn}_{idx}.jpg"), im)
            tile = cv2.resize(im, (420, 320))
            cv2.rectangle(tile, (0, 0), (190, 28), (20, 20, 20), -1)
            cv2.putText(tile, f"CLASS: {cn}", (8, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
            tiles.append(tile)
    if tiles:
        cols = 4
        rows = (len(tiles) + cols - 1) // cols
        blank = np.full((320, 420, 3), 245, dtype=np.uint8)
        while len(tiles) < rows * cols:
            tiles.append(blank)
        grid = np.vstack([np.hstack(tiles[r * cols : (r + 1) * cols]) for r in range(rows)])
        cv2.imwrite(str(SAMPLES_DIR / "grid_all_classes.jpg"), grid)

    summary = {
        "classes": CLASSES,
        "total_kept_images": len(records),
        "split_images": dict(split_imgs),
        "split_hard_negatives": dict(split_hn),
        "class_images_total": dict(cls_imgs_total),
        "class_boxes_total": dict(cls_boxes_total),
        "split_class_images": {s: dict(c) for s, c in cls_imgs_by_split.items()},
        "split_class_boxes": {s: dict(c) for s, c in cls_boxes_by_split.items()},
        "sources": [
            {"source": src, "license": src_license[src], "total_kept": src_totals[src], "per_class_images": dict(src_class_imgs[src])}
            for src in src_totals
        ],
        "dropped": dict(drops),
        "data_yaml": str(OUT / "data.yaml"),
        "samples_grid": str(SAMPLES_DIR / "grid_all_classes.jpg"),
    }
    (OUT / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
