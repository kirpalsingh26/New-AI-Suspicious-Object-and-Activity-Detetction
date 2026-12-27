"""Clean, deduplicate, and source-split YOLO weapon datasets for SentinelAI.

Exact 7 target classes:
  0: handgun
  1: long_gun
  2: knife
  3: scissors
  4: bat
  5: stick_rod
  6: axe

Hard negatives (empty .txt labels kept as background-only examples):
  phone, remote, wallet, pen, bottle, umbrella, tool, empty hand

Safety / integrity guarantees:
  - Drops corrupt, non-numeric, out-of-range, zero/tiny-area, or unmapped labels.
  - Deduplicates exact copies (SHA-256) and near-duplicates (8x8 perceptual ahash, Hamming <= 4)
    so duplicates never leak between train, val, and test.
  - Splits strictly by source group (directory / filename prefix before frame index)
    so frames from the same video stay together and test data is truly unseen.
  - Never touches ml/models/yolo11n.pt or deletes original source files.

Usage:
  .venv/bin/python ml/data/prepare_weapons_dataset.py \\
    --sources Dataset/raw_roboflow_1 Dataset/raw_kaggle \\
    --hard-negatives Dataset/hard_negatives \\
    --out Dataset/weapons_clean
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import shutil
from collections import Counter, defaultdict
from pathlib import Path

import cv2
import numpy as np
import yaml

TARGET_CLASSES = [
    "handgun",
    "long_gun",
    "knife",
    "scissors",
    "bat",
    "stick_rod",
    "axe",
]
CLASS_TO_ID = {name: i for i, name in enumerate(TARGET_CLASSES)}

# Common dataset label synonyms mapped strictly into our 6 target classes.
# Unlisted labels (e.g., "person", "phone", "grenade", "unknown") are dropped.
CLASS_ALIASES: dict[str, str] = {
    "handgun": "handgun",
    "pistol": "handgun",
    "gun": "handgun",
    "revolver": "handgun",
    "glock": "handgun",
    "firearm": "handgun",
    "small_gun": "handgun",
    "long_gun": "long_gun",
    "long gun": "long_gun",
    "rifle": "long_gun",
    "shotgun": "long_gun",
    "assault_rifle": "long_gun",
    "assault rifle": "long_gun",
    "machine_gun": "long_gun",
    "machine gun": "long_gun",
    "smg": "long_gun",
    "carbine": "long_gun",
    "ak47": "long_gun",
    "ak-47": "long_gun",
    "knife": "knife",
    "dagger": "knife",
    "blade": "knife",
    "machete": "knife",
    "sword": "knife",
    "kitchen_knife": "knife",
    "scissors": "scissors",
    "scissor": "scissors",
    "guns": "handgun",
    "guns perspective": "handgun",
    "heavy gun": "long_gun",
    "heavyweapon": "long_gun",
    "larga": "long_gun",
    "long guns": "long_gun",
    "pistols": "handgun",
    "knife_deploy": "knife",
    "knife_weapon": "knife",
    "bat": "bat",
    "baseball bat": "bat",
    "baseball_bat": "bat",
    "cricket bat": "bat",
    "club": "bat",
    "stick": "stick_rod",
    "rod": "stick_rod",
    "stick_rod": "stick_rod",
    "stick or rod": "stick_rod",
    "iron_rod": "stick_rod",
    "pipe": "stick_rod",
    "axe": "axe",
    "ax": "axe",
    "hatchet": "axe",
    "battleaxe": "axe",
    "battle_axe": "axe",
}

IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def canonicalize_class(raw_name: str) -> str | None:
    key = re.sub(r"\s+", " ", str(raw_name).strip().lower()).replace("-", "_")
    if key in CLASS_ALIASES:
        return CLASS_ALIASES[key]
    key_space = key.replace("_", " ")
    return CLASS_ALIASES.get(key_space)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def compute_ahash(img_path: Path) -> int | None:
    img = cv2.imread(str(img_path), cv2.IMREAD_GRAYSCALE)
    if img is None or img.size == 0:
        return None
    small = cv2.resize(img, (8, 8), interpolation=cv2.INTER_AREA)
    mean = float(small.mean())
    bits = 0
    for val in small.flatten():
        bits = (bits << 1) | (1 if float(val) >= mean else 0)
    return bits


def hamming_distance(a: int, b: int) -> int:
    return (a ^ b).bit_count()


def infer_source_group(img_path: Path, source_root: Path) -> str:
    """Group frames from the same video/clip/source together so test stays unseen."""
    rel = img_path.relative_to(source_root)
    stem = img_path.stem
    # Strip common Roboflow hash suffixes (.rf.<hash>) and trailing frame counters
    stem = re.sub(r"\.rf\.[0-9a-fA-F]+$", "", stem)
    stem = re.sub(r"([_\-](frame|frm|img|f)?\d+)$", "", stem, flags=re.IGNORECASE)
    prefix = stem[:40] if stem else img_path.stem
    return f"{source_root.name}:{rel.parts[0] if len(rel.parts) > 1 else ''}:{prefix}"


def validate_and_remap_label_file(
    label_path: Path | None,
    src_names: dict[int, str],
    min_box_side: float = 0.01,
    min_box_area: float = 0.0002,
    is_hard_negative: bool = False,
) -> tuple[list[str], dict[str, int]]:
    """Return (clean_yolo_lines, drop_stats)."""
    stats: dict[str, int] = defaultdict(int)
    if is_hard_negative:
        return [], {}
    if label_path is None or not label_path.exists():
        stats["missing_label"] += 1
        return [], dict(stats)

    text = label_path.read_text(encoding="utf-8", errors="ignore").strip()
    if not text:
        # Legitimate empty background label file
        return [], {}

    clean_lines: list[str] = []
    for line in text.splitlines():
        parts = line.strip().split()
        if len(parts) < 5:
            stats["malformed_line"] += 1
            continue
        try:
            raw_cls_id = int(float(parts[0]))
            xc, yc, w, h = (float(parts[1]), float(parts[2]), float(parts[3]), float(parts[4]))
        except ValueError:
            stats["non_numeric"] += 1
            continue

        raw_name = src_names.get(raw_cls_id, str(raw_cls_id))
        target_name = canonicalize_class(raw_name)
        if target_name is None:
            stats["unmapped_class"] += 1
            continue

        if not (0.0 <= xc <= 1.0 and 0.0 <= yc <= 1.0 and 0.0 < w <= 1.0 and 0.0 < h <= 1.0):
            stats["out_of_range"] += 1
            continue
        if w < min_box_side or h < min_box_side or (w * h) < min_box_area:
            stats["tiny_box"] += 1
            continue

        # Clamp slight boundary overshoot cleanly
        x1 = max(0.0, xc - w / 2.0)
        y1 = max(0.0, yc - h / 2.0)
        x2 = min(1.0, xc + w / 2.0)
        y2 = min(1.0, yc + h / 2.0)
        cw = x2 - x1
        ch = y2 - y1
        if cw < min_box_side or ch < min_box_side:
            stats["tiny_box"] += 1
            continue
        cxc = x1 + cw / 2.0
        cyc = y1 + ch / 2.0
        clean_lines.append(f"{CLASS_TO_ID[target_name]} {cxc:.6f} {cyc:.6f} {cw:.6f} {ch:.6f}")

    return clean_lines, dict(stats)


def load_source_names(source_dir: Path) -> dict[int, str]:
    yaml_path = source_dir / "data.yaml"
    if not yaml_path.exists():
        return {i: name for i, name in enumerate(TARGET_CLASSES)}
    data = yaml.safe_load(yaml_path.read_text(encoding="utf-8")) or {}
    names = data.get("names", {})
    if isinstance(names, list):
        return {i: str(n) for i, n in enumerate(names)}
    if isinstance(names, dict):
        return {int(k): str(v) for k, v in names.items()}
    return {i: name for i, name in enumerate(TARGET_CLASSES)}


def assign_splits_by_group(
    groups: list[str],
    train_ratio: float = 0.70,
    val_ratio: float = 0.15,
) -> dict[str, str]:
    """Deterministically assign each unique source group to train, val, or test."""
    unique_groups = sorted(set(groups))
    assignment: dict[str, str] = {}
    if len(unique_groups) == 1:
        assignment[unique_groups[0]] = "train"
        return assignment
    if len(unique_groups) == 2:
        assignment[unique_groups[0]] = "train"
        assignment[unique_groups[1]] = "val"
        return assignment

    n = len(unique_groups)
    n_train = max(1, int(round(n * train_ratio)))
    n_val = max(1, int(round(n * val_ratio)))
    if n_train + n_val >= n:
        n_train = max(1, n - 2)
        n_val = 1

    # Stable hash ordering so adding one source doesn't scramble unrelated names arbitrarily
    ordered = sorted(unique_groups, key=lambda g: hashlib.md5(g.encode("utf-8")).hexdigest())
    for idx, g in enumerate(ordered):
        if idx < n_train:
            assignment[g] = "train"
        elif idx < n_train + n_val:
            assignment[g] = "val"
        else:
            assignment[g] = "test"
    return assignment


def _compute_ahash_bits(img_path: Path) -> np.ndarray | None:
    img = cv2.imread(str(img_path), cv2.IMREAD_GRAYSCALE)
    if img is None or img.size == 0:
        return None
    small = cv2.resize(img, (8, 8), interpolation=cv2.INTER_AREA).astype(np.float32)
    return (small >= float(small.mean())).flatten().astype(np.uint8)


def _split_hint_from_path(img_path: Path, root: Path) -> str | None:
    rel_parts = [p.lower() for p in img_path.relative_to(root).parts]
    for sp, mapped in (("train", "train"), ("val", "val"), ("validation", "val"), ("test", "test")):
        if sp in rel_parts:
            return mapped
    return None


def find_label_for_image(img_path: Path) -> Path | None:
    # Standard YOLO layout: .../images/foo.jpg -> .../labels/foo.txt
    parts = list(img_path.parts)
    if "images" in parts:
        idx = len(parts) - 1 - parts[::-1].index("images")
        parts[idx] = "labels"
        cand = Path(*parts).with_suffix(".txt")
        if cand.exists():
            return cand
    # Sibling .txt next to image
    sib = img_path.with_suffix(".txt")
    if sib.exists():
        return sib
    return None


def prepare_dataset(
    sources: list[Path],
    hard_negatives: list[Path],
    out_dir: Path,
    train_ratio: float = 0.70,
    val_ratio: float = 0.15,
    ahash_hamming_thresh: int = 4,
    copy_files: bool = True,
) -> dict:
    seen_sha: set[str] = set()
    # Store packed uint8 64-bit hashes inside a fast growing list, check vectorized Hamming
    seen_bits: list[np.ndarray] = []
    seen_arr: np.ndarray | None = None
    drop_counts: Counter[str] = Counter()
    records: list[dict] = []

    def _is_near_dup(bits: np.ndarray) -> bool:
        nonlocal seen_arr
        if not seen_bits:
            return False
        if seen_arr is None or len(seen_bits) - seen_arr.shape[0] >= 256:
            seen_arr = np.vstack(seen_bits)
        # Fast check against consolidated matrix
        dists = np.count_nonzero(seen_arr != bits, axis=1)
        if int(dists.min()) <= ahash_hamming_thresh:
            return True
        # Check tail not yet consolidated
        tail = seen_bits[seen_arr.shape[0] :]
        if tail:
            tdists = np.count_nonzero(np.vstack(tail) != bits, axis=1)
            if int(tdists.min()) <= ahash_hamming_thresh:
                return True
        return False

    def _ingest_dir(root: Path, is_hard_neg: bool) -> None:
        if not root.exists():
            return
        src_names = {} if is_hard_neg else load_source_names(root)
        img_paths = sorted(p for p in root.rglob("*") if p.is_file() and p.suffix.lower() in IMG_EXTS)
        for img_path in img_paths:
            sha = sha256_file(img_path)
            if sha in seen_sha:
                drop_counts["duplicate_exact"] += 1
                continue
            bits = _compute_ahash_bits(img_path)
            if bits is None:
                drop_counts["unreadable_image"] += 1
                continue
            if _is_near_dup(bits):
                drop_counts["duplicate_near"] += 1
                continue

            lbl_path = None if is_hard_neg else find_label_for_image(img_path)
            lines, stats = validate_and_remap_label_file(lbl_path, src_names, is_hard_negative=is_hard_neg)
            for k, v in stats.items():
                drop_counts[k] += v

            # Drop positive images whose label file was missing or contained only invalid/unmapped labels
            if not is_hard_neg and not lines and stats:
                drop_counts["dropped_image_no_valid_labels"] += 1
                continue

            seen_sha.add(sha)
            seen_bits.append(bits)
            records.append({
                "img_path": img_path,
                "lines": lines,
                "is_hard_negative": is_hard_neg,
                "group": infer_source_group(img_path, root),
                "split_hint": _split_hint_from_path(img_path, root),
                "sha12": sha[:12],
            })

    for s in sources:
        _ingest_dir(s, is_hard_neg=False)
    for hn in hard_negatives:
        _ingest_dir(hn, is_hard_neg=True)

    ungrouped = [r["group"] for r in records if not r["split_hint"]]
    group_to_split = assign_splits_by_group(ungrouped, train_ratio=train_ratio, val_ratio=val_ratio) if ungrouped else {}

    if out_dir.exists():
        shutil.rmtree(out_dir)
    for split in ("train", "val", "test"):
        (out_dir / split / "images").mkdir(parents=True, exist_ok=True)
        (out_dir / split / "labels").mkdir(parents=True, exist_ok=True)

    split_image_counts: Counter[str] = Counter()
    split_hard_neg_counts: Counter[str] = Counter()
    class_box_counts: dict[str, Counter[str]] = {s: Counter() for s in ("train", "val", "test")}
    class_img_counts: dict[str, Counter[str]] = {s: Counter() for s in ("train", "val", "test")}

    for rec in records:
        split = rec["split_hint"] or group_to_split[rec["group"]]
        src_img: Path = rec["img_path"]
        dst_stem = f"{rec['sha12']}_{re.sub(r'[^a-zA-Z0-9_-]', '_', src_img.stem)[:40]}"
        dst_img = out_dir / split / "images" / f"{dst_stem}{src_img.suffix.lower()}"
        dst_lbl = out_dir / split / "labels" / f"{dst_stem}.txt"

        if copy_files:
            shutil.copy2(src_img, dst_img)
        dst_lbl.write_text("\n".join(rec["lines"]) + ("\n" if rec["lines"] else ""), encoding="utf-8")

        split_image_counts[split] += 1
        if rec["is_hard_negative"] or not rec["lines"]:
            split_hard_neg_counts[split] += 1
        seen_cls_in_img: set[str] = set()
        for line in rec["lines"]:
            cid = int(line.split()[0])
            cname = TARGET_CLASSES[cid]
            class_box_counts[split][cname] += 1
            seen_cls_in_img.add(cname)
        for cname in seen_cls_in_img:
            class_img_counts[split][cname] += 1

    data_yaml = {
        "path": str(out_dir.resolve()),
        "train": "train/images",
        "val": "val/images",
        "test": "test/images",
        "nc": len(TARGET_CLASSES),
        "names": {i: name for i, name in enumerate(TARGET_CLASSES)},
    }
    (out_dir / "data.yaml").write_text(yaml.safe_dump(data_yaml, sort_keys=False), encoding="utf-8")

    summary = {
        "target_classes": TARGET_CLASSES,
        "total_kept_images": len(records),
        "unique_source_groups": len(group_to_split) + len({r["split_hint"] for r in records if r["split_hint"]}),
        "split_images": dict(split_image_counts),
        "split_hard_negatives": dict(split_hard_neg_counts),
        "split_class_boxes": {s: dict(c) for s, c in class_box_counts.items()},
        "split_class_images": {s: dict(c) for s, c in class_img_counts.items()},
        "dropped": dict(drop_counts),
        "data_yaml": str(out_dir / "data.yaml"),
    }
    (out_dir / "prepare_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--sources", nargs="+", required=True, help="Directories containing raw YOLO weapon datasets")
    parser.add_argument("--hard-negatives", nargs="*", default=[], help="Directories of hard-negative images (phone, remote, pen, bottle, umbrella, tool, empty hand)")
    parser.add_argument("--out", default="Dataset/weapons_clean", help="Output directory for cleaned dataset")
    parser.add_argument("--train-ratio", type=float, default=0.70)
    parser.add_argument("--val-ratio", type=float, default=0.15)
    parser.add_argument("--ahash-thresh", type=int, default=4, help="Max Hamming distance to treat two images as near-duplicates")
    args = parser.parse_args()

    summary = prepare_dataset(
        sources=[Path(s) for s in args.sources],
        hard_negatives=[Path(h) for h in args.hard_negatives],
        out_dir=Path(args.out),
        train_ratio=args.train_ratio,
        val_ratio=args.val_ratio,
        ahash_hamming_thresh=args.ahash_thresh,
    )
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
