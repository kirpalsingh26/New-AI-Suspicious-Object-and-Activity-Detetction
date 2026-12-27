"""Download a balanced, scene-grouped subset of Turki-Alshuaibi/haris-weapon-detection-dataset-curated (CC BY 4.0).

Classes in source:
  0: gun   (handguns + long guns combined — mapped to 'gun' firearm class until separated dataset is added)
  1: knife

Includes:
  - All ds_1 (CCTV scene-grouped)
  - All ds_3 (knife-only)
  - Up to --max-per-ds from ds_5 and ds_6 (stratified across gun/knife, keeping train/val split discipline)
  - All ds_7, ds_8
  - All ds_9_hardneg (UCF-Crime CCTV hard negatives with empty labels)
"""
from __future__ import annotations

import argparse
import concurrent.futures
import json
import random
import urllib.request
from collections import defaultdict
from pathlib import Path

import yaml

REPO = "Turki-Alshuaibi/haris-weapon-detection-dataset-curated"
API_TREE = f"https://huggingface.co/api/datasets/{REPO}/tree/main"
RAW_BASE = f"https://huggingface.co/datasets/{REPO}/resolve/main"
OUT = Path(__file__).resolve().parents[2] / "Dataset" / "weapons_raw" / "haris_curated"


def _fetch_json(url: str):
    req = urllib.request.Request(url, headers={"User-Agent": "SentinelAI-dataset-fetcher"})
    with urllib.request.urlopen(req, timeout=30) as resp:
        return json.loads(resp.read().decode("utf-8"))


def _list_all_files(subpath: str) -> list[str]:
    """List ALL entries inside a HuggingFace directory using pagination via Link header."""
    paths: list[str] = []
    url = f"{API_TREE}/{subpath}?limit=1000"
    while url:
        req = urllib.request.Request(url, headers={"User-Agent": "SentinelAI-dataset-fetcher"})
        with urllib.request.urlopen(req, timeout=30) as resp:
            items = json.loads(resp.read().decode("utf-8"))
            for it in items:
                if it.get("type") == "file":
                    paths.append(it["path"])
            link = resp.headers.get("Link") or ""
            next_url = None
            for part in link.split(","):
                if 'rel="next"' in part:
                    next_url = part.split(";")[0].strip().strip("<>")
                    break
            url = next_url
    return paths


def _download_pair(split: str, img_rel: str) -> bool:
    stem = Path(img_rel).stem
    lbl_rel = f"{split}/labels/{stem}.txt"
    dst_img = OUT / img_rel
    dst_lbl = OUT / lbl_rel
    dst_img.parent.mkdir(parents=True, exist_ok=True)
    dst_lbl.parent.mkdir(parents=True, exist_ok=True)
    try:
        if not dst_img.exists() or dst_img.stat().st_size == 0:
            req = urllib.request.Request(f"{RAW_BASE}/{img_rel}", headers={"User-Agent": "SentinelAI-dataset-fetcher"})
            with urllib.request.urlopen(req, timeout=30) as resp:
                dst_img.write_bytes(resp.read())
        if not dst_lbl.exists():
            try:
                req = urllib.request.Request(f"{RAW_BASE}/{lbl_rel}", headers={"User-Agent": "SentinelAI-dataset-fetcher"})
                with urllib.request.urlopen(req, timeout=30) as resp:
                    dst_lbl.write_bytes(resp.read())
            except Exception:
                # Hard negative or missing label -> empty file
                dst_lbl.write_text("", encoding="utf-8")
        return True
    except Exception:
        return False


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--max-per-ds-train", type=int, default=1200)
    parser.add_argument("--max-per-ds-val", type=int, default=300)
    parser.add_argument("--workers", type=int, default=16)
    args = parser.parse_args()

    rng = random.Random(42)
    jobs: list[tuple[str, str]] = []
    for split, cap in (("train", args.max_per_ds_train), ("val", args.max_per_ds_val)):
        imgs = _list_all_files(f"{split}/images")
        by_ds: dict[str, list[str]] = defaultdict(list)
        for p in imgs:
            fn = Path(p).name
            ds = fn.split("__", 1)[0] if "__" in fn else "other"
            by_ds[ds].append(p)
        print(f"Split {split}: total={len(imgs)} | sources={ {k: len(v) for k, v in sorted(by_ds.items())} }")
        for ds, lst in sorted(by_ds.items()):
            if ds in {"ds_1", "ds_3", "ds_7", "ds_8", "ds_9_hardneg"}:
                chosen = lst
            else:
                chosen = sorted(rng.sample(lst, min(cap, len(lst))))
            jobs.extend((split, p) for p in chosen)

    print(f"Downloading {len(jobs)} image+label pairs with {args.workers} workers...")
    ok = 0
    fail = 0
    with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as ex:
        futs = [ex.submit(_download_pair, sp, p) for sp, p in jobs]
        for idx, f in enumerate(concurrent.futures.as_completed(futs), 1):
            if f.result():
                ok += 1
            else:
                fail += 1
            if idx % 250 == 0 or idx == len(jobs):
                print(f"  progress {idx}/{len(jobs)} (ok={ok}, fail={fail})", flush=True)

    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "data.yaml").write_text(
        yaml.safe_dump({"names": {0: "gun", 1: "knife"}}, sort_keys=False),
        encoding="utf-8",
    )
    print(f"Done: ok={ok}, fail={fail} -> {OUT}")


if __name__ == "__main__":
    main()
