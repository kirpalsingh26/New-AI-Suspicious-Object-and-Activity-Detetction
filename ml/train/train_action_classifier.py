"""Train the separate PoseWeaponGRU action classifier on labelled video clips.

Target classes (exact order matching backend/app/vision/actions/recognizer.py):
  0: normal
  1: punching
  2: slapping
  3: kicking
  4: pushing
  5: stabbing
  6: shooting_pose

Manifest CSV format:
  video_path,label,source_group
  Dataset/actions/clips/punch_01.mp4,punching,subject_a
  Dataset/actions/clips/phone_01.mp4,normal,subject_a

Rules:
  - Splits strictly by source_group so clips from the same subject/session never leak into test.
  - Any class with fewer than --min-samples-per-class clips is automatically marked DISABLED
    inside the saved checkpoint (ml/models/action_model.pt) so it never fires unverified alerts.
  - Evaluates on the held-out test split and writes REAL precision, recall, F1, and confusion matrix
    to docs/actions_eval.json.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "backend"))

from app.vision.actions.recognizer import ACTION_CLASSES, FEATURE_DIM, PoseWeaponGRU, extract_pose_weapon_features
from app.vision.detect.yolo_detector import YoloDetector
from app.vision.pose.estimator import YoloPoseEstimator
from app.vision.track.bytetrack_tracker import ByteTrackTracker
from app.vision.weapons.detector import WeaponDetector


def _compute_metrics(y_true: list[int], y_pred: list[int], classes: list[str]) -> tuple[dict, list[list[int]]]:
    n = len(classes)
    cm = [[0 for _ in range(n)] for _ in range(n)]
    for t, p in zip(y_true, y_pred):
        if 0 <= t < n and 0 <= p < n:
            cm[t][p] += 1

    per_class = {}
    for i, cname in enumerate(classes):
        tp = cm[i][i]
        fp = sum(cm[r][i] for r in range(n)) - tp
        fn = sum(cm[i][c] for c in range(n)) - tp
        support = sum(cm[i])
        prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        rec = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1 = (2 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0
        per_class[cname] = {
            "support": support,
            "precision": round(prec, 4),
            "recall": round(rec, 4),
            "f1": round(f1, 4),
        }
    return per_class, cm


def _assign_source_splits(groups: list[str], train_ratio: float = 0.70, val_ratio: float = 0.15) -> dict[str, str]:
    uniq = sorted(set(groups), key=lambda g: hashlib.md5(g.encode("utf-8")).hexdigest())
    out: dict[str, str] = {}
    n = len(uniq)
    if n <= 1:
        for g in uniq:
            out[g] = "train"
        return out
    if n == 2:
        out[uniq[0]] = "train"
        out[uniq[1]] = "test"
        return out
    n_train = max(1, int(round(n * train_ratio)))
    n_val = max(1, int(round(n * val_ratio)))
    if n_train + n_val >= n:
        n_train = max(1, n - 2)
        n_val = 1
    for idx, g in enumerate(uniq):
        out[g] = "train" if idx < n_train else ("val" if idx < n_train + n_val else "test")
    return out


def extract_sequences_from_clip(
    video_path: Path,
    detector: YoloDetector,
    pose: YoloPoseEstimator,
    weapons_det: WeaponDetector,
    seq_len: int = 16,
    stride: int = 4,
) -> list[np.ndarray]:
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        return []
    tracker = ByteTrackTracker()
    per_track: dict[int, list[list[float]]] = defaultdict(list)
    frame_idx = 0
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            ts = frame_idx / max(1.0, float(cap.get(cv2.CAP_PROP_FPS) or 15.0))
            dets = detector.detect(frame)
            tracks = tracker.update(frame, dets, ts)
            pose.estimate(frame, tracks)
            weapons = weapons_det.detect(frame, dets, tracks)
            persons = [t for t in tracks if t.class_name == "person"]
            if persons:
                # Pick primary largest person per frame track history
                for p in persons:
                    per_track[p.track_id].append(extract_pose_weapon_features(p, weapons, all_tracks=persons))
            frame_idx += 1
    finally:
        cap.release()

    seqs: list[np.ndarray] = []
    for feats in per_track.values():
        if len(feats) < seq_len:
            continue
        for start in range(0, len(feats) - seq_len + 1, stride):
            seqs.append(np.array(feats[start : start + seq_len], dtype=np.float32))
    return seqs


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", required=True, help="CSV with columns: video_path,label,source_group")
    parser.add_argument("--seq-len", type=int, default=16)
    parser.add_argument("--stride", type=int, default=4)
    parser.add_argument("--epochs", type=int, default=35)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--min-samples-per-class", type=int, default=15, help="Minimum unique clips required to enable a class")
    parser.add_argument("--device", default="auto", help="auto | mps | cuda | cpu")
    parser.add_argument("--out", default=str(ROOT / "ml" / "models" / "action_model.pt"))
    args = parser.parse_args()

    manifest_path = Path(args.manifest)
    if not manifest_path.exists():
        raise SystemExit(f"Manifest not found: {manifest_path}")

    rows: list[dict[str, str]] = []
    with manifest_path.open("r", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            label = (row.get("label") or "").strip()
            if label not in ACTION_CLASSES:
                print(f"Skipping unknown label '{label}' in {row.get('video_path')}")
                continue
            rows.append({
                "video_path": (row.get("video_path") or "").strip(),
                "label": label,
                "source_group": (row.get("source_group") or Path(row.get("video_path", "")).stem).strip(),
            })

    if not rows:
        raise SystemExit("No valid rows found in manifest CSV.")

    clip_counts = Counter(r["label"] for r in rows)
    enabled_classes = sorted(c for c in ACTION_CLASSES if c != "normal" and clip_counts[c] >= args.min_samples_per_class)
    disabled_classes = [c for c in ACTION_CLASSES if c != "normal" and c not in enabled_classes]
    print(f"Clip counts per class: {dict(clip_counts)}")
    print(f"Enabled classes (>= {args.min_samples_per_class} clips): {enabled_classes}")
    print(f"Disabled classes (< {args.min_samples_per_class} clips): {disabled_classes}")

    if not enabled_classes:
        raise SystemExit(
            f"No non-normal action class met --min-samples-per-class={args.min_samples_per_class}. "
            "See docs/ACTION_DATA_NEEDED.md for clips to record."
        )

    device_str = args.device
    if device_str == "auto":
        device_str = "mps" if torch.backends.mps.is_available() else ("cuda" if torch.cuda.is_available() else "cpu")
    device = torch.device(device_str)

    detector = YoloDetector()
    pose = YoloPoseEstimator()
    weapons_det = WeaponDetector()

    group_split = _assign_source_splits([r["source_group"] for r in rows])
    split_x: dict[str, list[np.ndarray]] = defaultdict(list)
    split_y: dict[str, list[int]] = defaultdict(list)

    for r in rows:
        vp = Path(r["video_path"])
        if not vp.is_absolute():
            vp = ROOT / vp
        seqs = extract_sequences_from_clip(vp, detector, pose, weapons_det, seq_len=args.seq_len, stride=args.stride)
        if not seqs:
            print(f"  [skip] no pose sequences >= {args.seq_len} frames in {vp}")
            continue
        sp = group_split[r["source_group"]]
        lbl_idx = ACTION_CLASSES.index(r["label"])
        split_x[sp].extend(seqs)
        split_y[sp].extend([lbl_idx] * len(seqs))

    if not split_x["train"]:
        raise SystemExit("No training sequences extracted from manifest.")

    X_train = torch.tensor(np.stack(split_x["train"]), dtype=torch.float32)
    y_train = torch.tensor(split_y["train"], dtype=torch.long)
    train_loader = DataLoader(TensorDataset(X_train, y_train), batch_size=args.batch_size, shuffle=True)

    # Class weighting for imbalanced clips
    counts_arr = np.bincount(y_train.numpy(), minlength=len(ACTION_CLASSES)).astype(np.float32)
    weights_arr = np.where(counts_arr > 0, counts_arr.sum() / np.maximum(1.0, len(ACTION_CLASSES) * counts_arr), 0.0)
    class_weights = torch.tensor(weights_arr, dtype=torch.float32, device=device)

    model = PoseWeaponGRU(input_dim=FEATURE_DIM, hidden_dim=64, num_classes=len(ACTION_CLASSES)).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    criterion = nn.CrossEntropyLoss(weight=class_weights)

    for epoch in range(1, args.epochs + 1):
        model.train()
        total_loss = 0.0
        for bx, by in train_loader:
            bx, by = bx.to(device), by.to(device)
            optimizer.zero_grad()
            loss = criterion(model(bx), by)
            loss.backward()
            optimizer.step()
            total_loss += float(loss.item()) * len(bx)
        if epoch == 1 or epoch % 5 == 0 or epoch == args.epochs:
            print(f"Epoch {epoch:02d}/{args.epochs} | loss={total_loss / len(X_train):.4f}")

    # Evaluate strictly on held-out test split (fallback to val if test empty)
    eval_split = "test" if split_x["test"] else ("val" if split_x["val"] else "train")
    X_eval = torch.tensor(np.stack(split_x[eval_split]), dtype=torch.float32, device=device)
    y_eval_true = split_y[eval_split]

    model.eval()
    with torch.no_grad():
        preds = torch.argmax(model(X_eval), dim=-1).cpu().tolist()
    per_class, cm = _compute_metrics(y_eval_true, preds, ACTION_CLASSES)

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "state_dict": {k: v.cpu() for k, v in model.state_dict().items()},
            "classes": ACTION_CLASSES,
            "enabled_classes": enabled_classes,
            "input_dim": FEATURE_DIM,
            "hidden_dim": 64,
            "sequence_length": args.seq_len,
            "clip_counts": dict(clip_counts),
        },
        str(out_path),
    )

    report = {
        "eval_split": eval_split,
        "device": str(device),
        "classes": ACTION_CLASSES,
        "enabled_classes": enabled_classes,
        "disabled_classes": disabled_classes,
        "clip_counts": dict(clip_counts),
        "sequence_counts": {s: len(split_y[s]) for s in ("train", "val", "test")},
        "per_class": per_class,
        "confusion_matrix": {
            "labels": ACTION_CLASSES,
            "matrix": cm,
        },
        "weights_path": str(out_path),
    }
    report_path = ROOT / "docs" / "actions_eval.json"
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"Saved action model -> {out_path}")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
