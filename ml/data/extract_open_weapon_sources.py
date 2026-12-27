"""Convert downloaded open/licensed datasets into YOLO folders for prepare_weapons_dataset.py.

Sources handled (all stored under Dataset/weapons_raw/, ignored by git):
  1. Hugging Face Subh775/WeaponDetection (CC BY 4.0) -> parquet files (COCO bbox format)
  2. Zenodo 16422779 Dangerous Items (CC BY-NC 4.0, academic) -> zip with YOLO labels + background images
  3. MS COCO val2017 (CC BY 4.0 annotations):
     - Positives: knife, scissors, baseball bat (mapped to knife, scissors, bat)
     - Hard negatives (empty .txt labels): cell phone, remote, bottle, umbrella (images NOT containing any weapon)

Never modifies original downloaded archives.
"""
from __future__ import annotations

import io
import json
import shutil
import zipfile
from collections import Counter
from pathlib import Path

import cv2
import numpy as np
import yaml
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
RAW = ROOT / "Dataset" / "weapons_raw"

# Exact feature order from Subh775/WeaponDetection Hugging Face card
HF_SUBH775_CLASSES = [
    "weapons", "Aggressor", "Blood", "Guns", "Guns perspective", "Hand", "Heavy Gun",
    "Knife", "Knife_Deploy", "Knife_Weapon", "Long guns", "Person", "Pistol", "Rifle",
    "Shotgun", "Stabbing", "Victim", "al", "guns", "handgun", "heavyweapon", "larga",
    "person", "pistol", "pistols", "rifle", "shotgun", "violence", "weapon",
]


def extract_hf_subh775() -> dict:
    import pyarrow.parquet as pq

    src_dir = RAW / "hf_subh775"
    out_dir = RAW / "yolo_hf_subh775"
    if out_dir.exists():
        shutil.rmtree(out_dir)

    stats: Counter[str] = Counter()
    kept_names = list(HF_SUBH775_CLASSES)
    name_to_id = {n: i for i, n in enumerate(kept_names)}

    for split_file, split_name in [("train.parquet", "train"), ("val.parquet", "val"), ("test.parquet", "test")]:
        pf = src_dir / split_file
        if not pf.exists():
            continue
        img_out = out_dir / split_name / "images"
        lbl_out = out_dir / split_name / "labels"
        img_out.mkdir(parents=True, exist_ok=True)
        lbl_out.mkdir(parents=True, exist_ok=True)

        table = pq.read_table(str(pf))
        # Read class names from HuggingFace parquet schema metadata if present
        meta_bytes = table.schema.metadata.get(b"huggingface") if table.schema.metadata else None
        split_names = kept_names
        if meta_bytes:
            try:
                hf_meta = json.loads(meta_bytes.decode("utf-8"))
                feat_names = (
                    hf_meta.get("info", {})
                    .get("features", {})
                    .get("objects", {})
                    .get("feature", {})
                    .get("category", {})
                    .get("names")
                )
                if not feat_names:
                    feat_names = (
                        hf_meta.get("info", {})
                        .get("features", {})
                        .get("objects", {})
                        .get("category", {})
                        .get("feature", {})
                        .get("names")
                    )
                if feat_names:
                    split_names = list(feat_names)
                    name_to_id = {n: i for i, n in enumerate(split_names)}
            except Exception:
                pass

        for batch in table.to_batches(max_chunksize=256):
            rows = batch.to_pylist()
            for r in rows:
                img_id = r.get("image_id", stats["seen"])
                stats["seen"] += 1
                img_info = r.get("image")
                raw_bytes = img_info.get("bytes") if isinstance(img_info, dict) else None
                if not raw_bytes:
                    stats["missing_bytes"] += 1
                    continue
                try:
                    with Image.open(io.BytesIO(raw_bytes)) as im:
                        im = im.convert("RGB")
                        w, h = im.size
                        stem = f"hf_{split_name}_{img_id}"
                        im.save(img_out / f"{stem}.jpg", quality=92)
                except Exception:
                    stats["bad_image"] += 1
                    continue

                objs = r.get("objects") or {}
                bboxes = objs.get("bbox") or []
                cats = objs.get("category") or []
                lines: list[str] = []
                for bb, cid in zip(bboxes, cats):
                    if len(bb) != 4:
                        continue
                    x, y, bw, bh = float(bb[0]), float(bb[1]), float(bb[2]), float(bb[3])
                    if bw <= 1 or bh <= 1 or w <= 1 or h <= 1:
                        continue
                    xc = (x + bw / 2.0) / w
                    yc = (y + bh / 2.0) / h
                    nw = bw / w
                    nh = bh / h
                    lines.append(f"{int(cid)} {xc:.6f} {yc:.6f} {nw:.6f} {nh:.6f}")
                (lbl_out / f"{stem}.txt").write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")
                stats[f"saved_{split_name}"] += 1

    (out_dir / "data.yaml").write_text(
        yaml.safe_dump({"names": {i: n for i, n in enumerate(split_names)}}, sort_keys=False),
        encoding="utf-8",
    )
    return dict(stats)


def extract_zenodo_dangerous() -> dict:
    zip_path = RAW / "zenodo_dangerous" / "dangerous_items.zip"
    if not zip_path.exists():
        return {"skipped": "zip_missing"}
    out_dir = RAW / "zenodo_extracted"
    if not out_dir.exists():
        out_dir.mkdir(parents=True, exist_ok=True)
        with zipfile.ZipFile(zip_path, "r") as zf:
            zf.extractall(out_dir)

    # Locate data.yaml inside extracted folder
    yamls = sorted(out_dir.rglob("*.yaml")) + sorted(out_dir.rglob("*.yml"))
    found_imgs = sum(1 for p in out_dir.rglob("*") if p.suffix.lower() in {".jpg", ".jpeg", ".png"})
    return {"extracted_dir": str(out_dir), "images_found": found_imgs, "yamls": [str(y) for y in yamls]}


def extract_coco_val2017(max_hard_neg: int = 800) -> dict:
    coco_dir = RAW / "coco_val2017"
    val_zip = coco_dir / "val2017.zip"
    ann_zip = coco_dir / "annotations_trainval2017.zip"
    if not val_zip.exists() or not ann_zip.exists():
        return {"skipped": "coco_zips_missing"}

    ext_dir = coco_dir / "extracted"
    if not (ext_dir / "val2017").exists():
        ext_dir.mkdir(parents=True, exist_ok=True)
        with zipfile.ZipFile(val_zip, "r") as zf:
            zf.extractall(ext_dir)
    ann_file = ext_dir / "annotations" / "instances_val2017.json"
    if not ann_file.exists():
        with zipfile.ZipFile(ann_zip, "r") as zf:
            for member in zf.namelist():
                if member.endswith("instances_val2017.json"):
                    zf.extract(member, ext_dir)

    data = json.loads(ann_file.read_text(encoding="utf-8"))
    cats = {c["id"]: c["name"] for c in data["categories"]}
    imgs = {im["id"]: im for im in data["images"]}

    pos_names = {"knife": 0, "scissors": 1, "baseball bat": 2}
    neg_names = {"cell phone", "remote", "bottle", "umbrella"}

    img_pos: dict[int, list[str]] = {}
    img_has_neg: set[int] = set()
    img_has_pos: set[int] = set()

    for ann in data["annotations"]:
        if ann.get("iscrowd"):
            continue
        cname = cats.get(ann["category_id"], "")
        iid = ann["image_id"]
        if cname in pos_names:
            img_has_pos.add(iid)
            im = imgs[iid]
            w, h = float(im["width"]), float(im["height"])
            x, y, bw, bh = [float(v) for v in ann["bbox"]]
            if bw <= 1 or bh <= 1:
                continue
            xc, yc, nw, nh = (x + bw / 2) / w, (y + bh / 2) / h, bw / w, bh / h
            img_pos.setdefault(iid, []).append(f"{pos_names[cname]} {xc:.6f} {yc:.6f} {nw:.6f} {nh:.6f}")
        elif cname in neg_names:
            img_has_neg.add(iid)

    pos_out = RAW / "yolo_coco_weapons"
    hn_out = RAW / "hard_neg_coco"
    if pos_out.exists():
        shutil.rmtree(pos_out)
    if hn_out.exists():
        shutil.rmtree(hn_out)
    (pos_out / "images").mkdir(parents=True, exist_ok=True)
    (pos_out / "labels").mkdir(parents=True, exist_ok=True)
    hn_out.mkdir(parents=True, exist_ok=True)

    for iid, lines in img_pos.items():
        fn = imgs[iid]["file_name"]
        src = ext_dir / "val2017" / fn
        if src.exists():
            shutil.copy2(src, pos_out / "images" / f"coco_{fn}")
            (pos_out / "labels" / f"coco_{Path(fn).stem}.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")

    (pos_out / "data.yaml").write_text(
        yaml.safe_dump({"names": {0: "knife", 1: "scissors", 2: "baseball bat"}}, sort_keys=False),
        encoding="utf-8",
    )

    neg_candidates = sorted(img_has_neg - img_has_pos)[:max_hard_neg]
    for iid in neg_candidates:
        fn = imgs[iid]["file_name"]
        src = ext_dir / "val2017" / fn
        if src.exists():
            shutil.copy2(src, hn_out / f"coconeg_{fn}")

    return {"coco_pos_images": len(img_pos), "coco_hard_neg_images": len(neg_candidates)}


if __name__ == "__main__":
    print("HF:", json.dumps(extract_hf_subh775(), indent=2))
    print("ZENODO:", json.dumps(extract_zenodo_dangerous(), indent=2))
    print("COCO:", json.dumps(extract_coco_val2017(), indent=2))
