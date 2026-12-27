"""Build leak-free, deduplicated, verified canonical weapon labels from CC BY 4.0 sources.

Sources:
  - Dataset/weapons_raw/haris_curated (CC BY 4.0): gun (handgun+rifle combined), knife, + UCF-Crime hard negatives
  - Dataset/weapons_raw/yolo_coco_weapons (CC BY 4.0): knife, scissors, baseball bat -> bat
  - Dataset/weapons_raw/hard_neg_coco (CC BY 4.0): cell phone, remote, bottle, umbrella (empty labels)

Note: Subh775/WeaponDetection is intentionally EXCLUDED after visual QA revealed
corrupted/shifted bounding-box metadata (5,216 out-of-bounds boxes + boxes on empty background).

Source labels are normalized to the shared seven-class runtime taxonomy. A generic
`gun` source label is mapped to `handgun` as requested; it is not relabeled as a rifle.
"""
from __future__ import annotations

import hashlib
import json
import re
import shutil
from collections import Counter
from pathlib import Path

import cv2
import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[2]
RAW = ROOT / "Dataset" / "weapons_raw"
OUT = ROOT / "Dataset" / "weapons_clean"

CLASSES = ["handgun", "long_gun", "knife", "scissors", "bat", "stick_rod", "axe"]
C2ID = {c: i for i, c in enumerate(CLASSES)}
MAP_NAME = {
    "gun": "handgun",
    "pistol": "handgun",
    "handgun": "handgun",
    "rifle": "long_gun",
    "shotgun": "long_gun",
    "long gun": "long_gun",
    "long_gun": "long_gun",
    "knife": "knife",
    "scissors": "scissors",
    "baseball bat": "bat",
    "bat": "bat",
    "club": "bat",
    "stick": "stick_rod",
    "rod": "stick_rod",
    "stick or rod": "stick_rod",
    "stick_rod": "stick_rod",
    "axe": "axe",
}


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


def clean_lines(lbl_path: Path, src_names: dict[int, str], is_hn: bool = False) -> tuple[list[str], bool]:
    """Return (valid_yolo_lines, has_error)."""
    if is_hn:
        return [], False
    if not lbl_path.exists():
        return [], True
    txt = lbl_path.read_text(encoding="utf-8", errors="ignore").strip()
    if not txt:
        # Legitimate empty hard-negative background label (e.g. UCF-Crime ds_9_hardneg)
        return [], False
    out: list[str] = []
    bad = False
    for line in txt.splitlines():
        parts = line.split()
        if len(parts) < 5:
            bad = True
            continue
        try:
            cid = int(float(parts[0]))
            xc, yc, w, h = map(float, parts[1:5])
        except ValueError:
            bad = True
            continue
        cname = MAP_NAME.get(src_names.get(cid, "").strip().lower())
        if not cname:
            continue
        if not (0.0 <= xc <= 1.0 and 0.0 <= yc <= 1.0 and 0.01 <= w <= 1.0 and 0.01 <= h <= 1.0):
            bad = True
            continue
        if w * h < 0.0002:
            bad = True
            continue
        # Clamp slight overshoot
        x1, y1 = max(0.0, xc - w / 2), max(0.0, yc - h / 2)
        x2, y2 = min(1.0, xc + w / 2), min(1.0, yc + h / 2)
        cw, ch = x2 - x1, y2 - y1
        if cw < 0.01 or ch < 0.01:
            bad = True
            continue
        out.append(f"{C2ID[cname]} {x1 + cw/2:.6f} {y1 + ch/2:.6f} {cw:.6f} {ch:.6f}")
    return out, (bad and not out)


def main() -> None:
    seen_sha: set[str] = set()
    seen_bits: list[np.ndarray] = []
    seen_arr: np.ndarray | None = None
    drops: Counter[str] = Counter()
    records: list[dict] = []

    def is_near_dup(bits: np.ndarray) -> bool:
        nonlocal seen_arr
        if not seen_bits:
            return False
        if seen_arr is None or len(seen_bits) - seen_arr.shape[0] >= 256:
            seen_arr = np.vstack(seen_bits)
        if int(np.count_nonzero(seen_arr != bits, axis=1).min()) <= 3:
            return True
        tail = seen_bits[seen_arr.shape[0] :]
        if tail and int(np.count_nonzero(np.vstack(tail) != bits, axis=1).min()) <= 3:
            return True
        return False

    def add_record(img_p: Path, lbl_p: Path, src_names: dict[int, str], source_tag: str, group_key: str, split_hint: str | None, is_hn: bool = False):
        sha = sha256_file(img_p)
        if sha in seen_sha:
            drops["dup_exact"] += 1
            return
        bits = ahash_bits(img_p)
        if bits is None:
            drops["unreadable"] += 1
            return
        if is_near_dup(bits):
            drops["dup_near"] += 1
            return
        lines, bad = clean_lines(lbl_p, src_names, is_hn=is_hn)
        if bad:
            drops["invalid_label"] += 1
            return
        seen_sha.add(sha)
        seen_bits.append(bits)
        records.append({
            "img": img_p,
            "lines": lines,
            "source": source_tag,
            "group": group_key,
            "split_hint": split_hint,
            "is_hn": is_hn or (not lines),
            "sha12": sha[:12],
        })

    # 1. haris_curated (CC BY 4.0)
    hroot = RAW / "haris_curated"
    hnames = {0: "gun", 1: "knife"}
    for orig_sp in ("train", "val"):
        idir = hroot / orig_sp / "images"
        ldir = hroot / orig_sp / "labels"
        if not idir.exists():
            continue
        for img_p in sorted(idir.iterdir()):
            if img_p.suffix.lower() not in {".jpg", ".jpeg", ".png"}:
                continue
            fn = img_p.stem
            ds = fn.split("__", 1)[0] if "__" in fn else "haris"
            # Preserve scene grouping for ds_1 CCTV video frames
            if ds == "ds_1":
                scene = re.sub(r"_\d+$", "", fn)
                grp = f"haris_ds1:{scene}"
                hv = int(hashlib.md5(scene.encode()).hexdigest(), 16) % 100
                sp_hint = "train" if hv < 70 else ("val" if hv < 85 else "test")
            else:
                grp = f"haris:{ds}:{fn}"
                hv = int(hashlib.md5(grp.encode()).hexdigest(), 16) % 100
                sp_hint = "train" if hv < 70 else ("val" if hv < 85 else "test")
            add_record(img_p, ldir / f"{fn}.txt", hnames, f"haris_{ds}", grp, sp_hint, is_hn=(ds == "ds_9_hardneg"))

    # 2. COCO val2017 positive weapons (knife, scissors, bat) -> stratified 70/15/15 by image hash
    croot = RAW / "yolo_coco_weapons"
    cnames = {0: "knife", 1: "scissors", 2: "baseball bat"}
    for img_p in sorted((croot / "images").iterdir()):
        if img_p.suffix.lower() not in {".jpg", ".jpeg", ".png"}:
            continue
        hv = int(hashlib.md5(img_p.stem.encode()).hexdigest(), 16) % 100
        sp_hint = "train" if hv < 70 else ("val" if hv < 85 else "test")
        add_record(img_p, croot / "labels" / f"{img_p.stem}.txt", cnames, "coco_val2017_pos", f"coco:{img_p.stem}", sp_hint)

    # 3. COCO val2017 hard negatives (cell phone, remote, bottle, umbrella) -> 70/15/15
    hnroot = RAW / "hard_neg_coco"
    for img_p in sorted(hnroot.iterdir()):
        if img_p.suffix.lower() not in {".jpg", ".jpeg", ".png"}:
            continue
        hv = int(hashlib.md5(img_p.stem.encode()).hexdigest(), 16) % 100
        sp_hint = "train" if hv < 70 else ("val" if hv < 85 else "test")
        add_record(img_p, img_p, {}, "coco_val2017_hardneg", f"cocohn:{img_p.stem}", sp_hint, is_hn=True)

    # Write clean dataset
    if OUT.exists():
        shutil.rmtree(OUT)
    for sp in ("train", "val", "test"):
        (OUT / sp / "images").mkdir(parents=True, exist_ok=True)
        (OUT / sp / "labels").mkdir(parents=True, exist_ok=True)

    sp_imgs: Counter[str] = Counter()
    sp_hn: Counter[str] = Counter()
    cls_imgs = {sp: Counter() for sp in ("train", "val", "test")}
    cls_boxes = {sp: Counter() for sp in ("train", "val", "test")}
    src_counts: Counter[str] = Counter()

    for r in records:
        sp = r["split_hint"] or "train"
        dst_stem = f"{r['sha12']}_{re.sub(r'[^a-zA-Z0-9_-]', '_', r['img'].stem)[:40]}"
        shutil.copy2(r["img"], OUT / sp / "images" / f"{dst_stem}{r['img'].suffix.lower()}")
        (OUT / sp / "labels" / f"{dst_stem}.txt").write_text("\n".join(r["lines"]) + ("\n" if r["lines"] else ""), encoding="utf-8")
        sp_imgs[sp] += 1
        src_counts[r["source"]] += 1
        if r["is_hn"]:
            sp_hn[sp] += 1
        seen_c: set[str] = set()
        for line in r["lines"]:
            cn = CLASSES[int(line.split()[0])]
            cls_boxes[sp][cn] += 1
            seen_c.add(cn)
        for cn in seen_c:
            cls_imgs[sp][cn] += 1

    data_yaml = {
        "path": str(OUT.resolve()),
        "train": "train/images",
        "val": "val/images",
        "test": "test/images",
        "nc": len(CLASSES),
        "names": {i: c for i, c in enumerate(CLASSES)},
    }
    (OUT / "data.yaml").write_text(yaml.safe_dump(data_yaml, sort_keys=False), encoding="utf-8")

    summary = {
        "classes": CLASSES,
        "total_images": len(records),
        "split_images": dict(sp_imgs),
        "split_hard_negatives": dict(sp_hn),
        "split_class_images": {s: dict(c) for s, c in cls_imgs.items()},
        "split_class_boxes": {s: dict(c) for s, c in cls_boxes.items()},
        "source_counts": dict(src_counts.most_common()),
        "dropped": dict(drops),
        "data_yaml": str(OUT / "data.yaml"),
    }
    (OUT / "prepare_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
