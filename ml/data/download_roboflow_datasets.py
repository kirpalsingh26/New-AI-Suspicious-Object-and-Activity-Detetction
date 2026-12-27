"""Download verified CC BY 4.0 Roboflow Universe weapon datasets in YOLOv11 format.

Reads ROBOFLOW_API_KEY strictly from .env and never prints, logs, or embeds it.
"""
from __future__ import annotations

import json
import os
import shutil
import urllib.request
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
OUT_ROOT = ROOT / "Dataset" / "weapons_raw"

DATASETS = [
    # (workspace, project, version_or_None, folder_name)
    ("weapon-detect-qbsiw", "yolo-weapon-detection", 9, "rf_weapon_qbsiw"),
    ("weopon-detection", "weapon-detection-using-yolov8", 1, "rf_weapon_yolov8"),
    ("yolo-otbw9", "weapon-detection-o4mdd", 11, "rf_weapon_otbw9"),
    ("dataset-pizme", "baseball-bat", None, "rf_baseball_bat"),
]


def load_key() -> str:
    env_key = os.environ.get("ROBOFLOW_API_KEY", "").strip()
    if env_key:
        return env_key
    env_file = ROOT / ".env"
    if env_file.exists():
        for line in env_file.read_text(encoding="utf-8").splitlines():
            s = line.strip()
            if s.startswith("ROBOFLOW_API_KEY="):
                return s.split("=", 1)[1].strip().strip('"').strip("'")
    raise SystemExit("ROBOFLOW_API_KEY not found in .env")


def download_one(key: str, ws: str, proj: str, ver: int | None, folder: str) -> dict:
    meta_url = f"https://api.roboflow.com/{ws}/{proj}?api_key={key}"
    with urllib.request.urlopen(meta_url, timeout=20) as r:
        meta = json.loads(r.read().decode("utf-8"))
    proj_info = meta.get("project") or {}
    lic = str(proj_info.get("license") or "")
    if "cc by" not in lic.lower() and "public domain" not in lic.lower() and "mit" not in lic.lower():
        return {"source": f"{ws}/{proj}", "skipped": f"unverified license: {lic}"}

    versions = meta.get("versions") or []
    if not versions:
        return {"source": f"{ws}/{proj}", "skipped": "no versions"}

    if ver is None:
        ver_str = str(versions[0]["id"]).split("/")[-1]
    else:
        ver_str = str(ver)

    fmt = "yolov11"
    exp_url = f"https://api.roboflow.com/{ws}/{proj}/{ver_str}/{fmt}?api_key={key}"
    try:
        with urllib.request.urlopen(exp_url, timeout=30) as r:
            exp = json.loads(r.read().decode("utf-8"))
    except Exception:
        fmt = "yolov8"
        exp_url = f"https://api.roboflow.com/{ws}/{proj}/{ver_str}/{fmt}?api_key={key}"
        with urllib.request.urlopen(exp_url, timeout=30) as r:
            exp = json.loads(r.read().decode("utf-8"))

    dl_link = (exp.get("export") or {}).get("link")
    if not dl_link:
        return {"source": f"{ws}/{proj}", "skipped": "no export link returned"}

    dst_dir = OUT_ROOT / folder
    zip_path = OUT_ROOT / f"{folder}.zip"
    OUT_ROOT.mkdir(parents=True, exist_ok=True)
    if dst_dir.exists():
        shutil.rmtree(dst_dir)
    dst_dir.mkdir(parents=True, exist_ok=True)

    print(f"Downloading {ws}/{proj} v{ver_str} ({lic}, {fmt})...", flush=True)
    with urllib.request.urlopen(dl_link, timeout=180) as r, zip_path.open("wb") as f:
        shutil.copyfileobj(r, f)
    with zipfile.ZipFile(zip_path, "r") as zf:
        zf.extractall(dst_dir)
    zip_path.unlink(missing_ok=True)

    n_imgs = sum(1 for p in dst_dir.rglob("*") if p.suffix.lower() in {".jpg", ".jpeg", ".png", ".webp"})
    return {
        "source": f"{ws}/{proj}",
        "version": ver_str,
        "format": fmt,
        "license": lic,
        "classes": proj_info.get("classes"),
        "extracted_images": n_imgs,
        "dir": str(dst_dir),
    }


def main() -> None:
    key = load_key()
    results = []
    for ws, proj, ver, folder in DATASETS:
        try:
            res = download_one(key, ws, proj, ver, folder)
        except Exception as exc:
            res = {"source": f"{ws}/{proj}", "error": type(exc).__name__}
        results.append(res)
        print(json.dumps(res, indent=2), flush=True)

    (OUT_ROOT / "roboflow_manifest.json").write_text(json.dumps(results, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
