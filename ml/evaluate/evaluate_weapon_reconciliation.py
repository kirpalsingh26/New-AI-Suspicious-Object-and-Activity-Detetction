"""Compare canonical weapon detections on a held-out split and an unlabelled video."""
from __future__ import annotations

import argparse
import json
import sys
from collections import Counter, defaultdict, deque
from pathlib import Path
from typing import Any

import cv2
import yaml

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "backend"))

from ml.data.prepare_weapons_dataset import canonicalize_class
from app.core.config import config_manager, select_device
from app.services.pipeline import _box_iou, suppress_conflicting_coco_detections
from app.vision.detect.yolo_detector import YoloDetector
from app.vision.hands.analyzer import MediaPipeHandAnalyzer
from app.vision.pose.estimator import YoloPoseEstimator
from app.vision.track.bytetrack_tracker import ByteTrackTracker
from app.vision.weapons.detector import WeaponDetector


def _read_names(data: dict[str, Any]) -> dict[int, str]:
    names = data.get("names") or {}
    if isinstance(names, list):
        return {idx: str(name) for idx, name in enumerate(names)}
    return {int(idx): str(name) for idx, name in names.items()}


def _image_label_path(image_path: Path) -> Path:
    parts = list(image_path.parts)
    if "images" in parts:
        parts[parts.index("images")] = "labels"
        return Path(*parts).with_suffix(".txt")
    return image_path.with_suffix(".txt")


def _load_ground_truth(image_path: Path, names: dict[int, str], width: int, height: int) -> list[tuple[str, tuple[float, float, float, float]]]:
    labels = _image_label_path(image_path)
    if not labels.exists():
        return []
    out = []
    for line in labels.read_text(encoding="utf-8", errors="ignore").splitlines():
        parts = line.split()
        if len(parts) < 5:
            continue
        class_id = int(float(parts[0]))
        class_name = canonicalize_class(names.get(class_id, ""))
        if class_name is None:
            continue
        xc, yc, bw, bh = map(float, parts[1:5])
        out.append((
            class_name,
            ((xc - bw / 2) * width, (yc - bh / 2) * height, (xc + bw / 2) * width, (yc + bh / 2) * height),
        ))
    return out


def evaluate_heldout_images(
    model_path: Path,
    data_yaml: Path,
    confidence: float,
    iou_threshold: float,
    imgsz: int,
    device: str,
) -> dict[str, Any]:
    from ultralytics import YOLO

    data = yaml.safe_load(data_yaml.read_text(encoding="utf-8"))
    names = _read_names(data)
    classes = [canonicalize_class(name) for name in names.values()]
    class_names = sorted({name for name in classes if name is not None})
    matrix_labels = class_names + ["background"]
    matrix = [[0 for _ in matrix_labels] for _ in matrix_labels]
    root = Path(data.get("path") or data_yaml.parent)
    test_dir = root / str(data.get("test", "test/images"))
    image_paths = sorted(
        p for p in test_dir.rglob("*")
        if p.is_file() and p.suffix.lower() in {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
    )
    model = YOLO(str(model_path))
    for batch_start in range(0, len(image_paths), 16):
        batch_paths = image_paths[batch_start : batch_start + 16]
        results = model.predict(
            source=[str(path) for path in batch_paths],
            conf=confidence,
            iou=0.7,
            imgsz=imgsz,
            device=device,
            verbose=False,
        )
        for image_path, result in zip(batch_paths, results):
            height, width = result.orig_shape
            predicted = []
            if result.boxes is not None:
                for box, score, class_id in zip(
                    result.boxes.xyxy.cpu().numpy(),
                    result.boxes.conf.cpu().numpy(),
                    result.boxes.cls.cpu().numpy().astype(int),
                ):
                    class_name = canonicalize_class(result.names.get(int(class_id), ""))
                    if class_name in class_names:
                        predicted.append((class_name, tuple(float(v) for v in box), float(score)))

            truth = _load_ground_truth(image_path, names, width, height)
            pairs = sorted(
                (
                    (_box_iou(gt_box, pred_box), pred_score, gt_idx, pred_idx)
                    for gt_idx, (_, gt_box) in enumerate(truth)
                    for pred_idx, (_, pred_box, pred_score) in enumerate(predicted)
                ),
                reverse=True,
            )
            matched_gt: set[int] = set()
            matched_pred: set[int] = set()
            for overlap, _, gt_idx, pred_idx in pairs:
                if overlap < iou_threshold:
                    break
                if gt_idx in matched_gt or pred_idx in matched_pred:
                    continue
                gt_class = class_names.index(truth[gt_idx][0])
                pred_class = class_names.index(predicted[pred_idx][0])
                matrix[gt_class][pred_class] += 1
                matched_gt.add(gt_idx)
                matched_pred.add(pred_idx)
            background_idx = len(class_names)
            for gt_idx, (gt_name, _) in enumerate(truth):
                if gt_idx not in matched_gt:
                    matrix[class_names.index(gt_name)][background_idx] += 1
            for pred_idx, (pred_name, _, _) in enumerate(predicted):
                if pred_idx not in matched_pred:
                    matrix[background_idx][class_names.index(pred_name)] += 1

    per_class = {}
    for idx, name in enumerate(class_names):
        tp = matrix[idx][idx]
        fp = sum(matrix[row][idx] for row in range(len(matrix)) if row != idx)
        fn = sum(matrix[idx][col] for col in range(len(matrix)) if col != idx)
        ground_truth_instances = sum(matrix[idx])
        predicted_instances = sum(matrix[row][idx] for row in range(len(matrix)))
        precision = tp / max(1, tp + fp)
        recall = tp / max(1, tp + fn)
        per_class[name] = {
            "precision": round(precision, 4),
            "recall": round(recall, 4),
            "f1": round(2 * precision * recall / max(1e-9, precision + recall), 4),
            "true_positives": tp,
            "false_positives": fp,
            "false_negatives": fn,
            "ground_truth_instances": ground_truth_instances,
            "predicted_instances": predicted_instances,
        }
    supported_classes = [
        value for value in per_class.values() if value["ground_truth_instances"] > 0
    ]
    macro_precision = sum(value["precision"] for value in supported_classes) / max(1, len(supported_classes))
    macro_recall = sum(value["recall"] for value in supported_classes) / max(1, len(supported_classes))
    macro_f1 = sum(value["f1"] for value in supported_classes) / max(1, len(supported_classes))
    handgun_idx = class_names.index("handgun") if "handgun" in class_names else None
    knife_idx = class_names.index("knife") if "knife" in class_names else None
    return {
        "model": str(model_path),
        "dataset": str(data_yaml),
        "split": "test",
        "images": len(image_paths),
        "confidence_threshold": confidence,
        "iou_threshold": iou_threshold,
        "class_labels": matrix_labels,
        "confusion_matrix_true_rows_predicted_columns": matrix,
        "gun_knife_confusion": {
            "handgun_predicted_as_knife": matrix[handgun_idx][knife_idx] if handgun_idx is not None and knife_idx is not None else 0,
            "knife_predicted_as_handgun": matrix[knife_idx][handgun_idx] if handgun_idx is not None and knife_idx is not None else 0,
        },
        "macro_classes": [name for name, value in per_class.items() if value["ground_truth_instances"] > 0],
        "macro": {
            "precision": round(macro_precision, 4),
            "recall": round(macro_recall, 4),
            "f1": round(macro_f1, 4),
        },
        "per_class": per_class,
    }


def _legacy_nms(candidates: list[dict[str, Any]]) -> list[dict[str, Any]]:
    ordered = sorted(candidates, key=lambda candidate: candidate["confidence"], reverse=True)
    kept = []
    for candidate in ordered:
        if any(
            prior["canonical_class"] == candidate["canonical_class"]
            and _box_iou(tuple(prior["bbox"]), tuple(candidate["bbox"])) >= 0.5
            for prior in kept
        ):
            continue
        kept.append(candidate)
    return kept


def evaluate_video(
    video_path: Path,
    model_path: Path,
    detector: YoloDetector,
    pose: YoloPoseEstimator,
    hands: MediaPipeHandAnalyzer,
    max_frames: int | None = None,
    per_class_thresholds: dict[str, float] | None = None,
) -> dict[str, Any]:
    from ultralytics import YOLO

    weapon_detector = WeaponDetector(proxy_yolo_model=detector._model)
    if per_class_thresholds is not None:
        weapon_detector.per_class_thresholds = {
            str(name).lower(): float(value) for name, value in per_class_thresholds.items()
        }
    weapon_detector._model = YOLO(str(model_path))
    weapon_detector.model_path = model_path
    weapon_detector._status = "ready"
    weapon_detector.reset_camera(1, reset_ids=True)
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Could not open video: {video_path}")
    fps = float(cap.get(cv2.CAP_PROP_FPS) or 25.0)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    frame_width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    frame_height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    limit = min(total_frames, max_frames) if max_frames else total_frames
    tracker = ByteTrackTracker()
    legacy_hits: dict[tuple[int, str], deque[bool]] = {}
    raw_counts: Counter[str] = Counter()
    legacy_counts: Counter[str] = Counter()
    object_frame_counts: Counter[str] = Counter()
    object_labels: dict[int, set[str]] = defaultdict(set)
    object_scores: dict[int, dict[str, float]] = {}
    alert_object_ids: set[int] = set()
    legacy_alert_keys: set[tuple[int, str]] = set()
    raw_records = []
    frames = 0

    for frame_index in range(limit):
        ok, frame = cap.read()
        if not ok:
            break
        frames += 1
        timestamp = frame_index / fps
        detections = detector.detect(frame)
        tracks = tracker.update(frame, detections, timestamp)
        pose.estimate(frame, tracks)
        hands.analyze(frame, tracks, detections)
        frame_raw: list[dict[str, Any]] = []
        weapons = weapon_detector.detect(frame, detections, tracks, camera_id=1, raw_out=frame_raw)
        detections, tracks = suppress_conflicting_coco_detections(detections, tracks, weapons)

        for candidate in frame_raw:
            raw_counts[candidate["source"]] += 1
            raw_records.append({
                "frame": frame_index,
                "time_s": round(timestamp, 3),
                **candidate,
            })
        for weapon in weapons:
            object_frame_counts[weapon.class_name] += 1
            if weapon.object_id is not None:
                object_labels[weapon.object_id].add(weapon.class_name)
                object_scores[weapon.object_id] = weapon.class_scores
                if weapon.consecutive_hits >= weapon_detector.frames_required:
                    alert_object_ids.add(weapon.object_id)

        kept_legacy = _legacy_nms(frame_raw)
        frame_seen_keys: set[tuple[int, str]] = set()
        for candidate in kept_legacy:
            class_name = candidate["canonical_class"]
            legacy_counts[class_name] += 1
            tid, _ = weapon_detector._link_to_person(tuple(candidate["bbox"]), tracks)
            key = (tid if tid is not None else -1, class_name)
            frame_seen_keys.add(key)
            hit_window = legacy_hits.setdefault(key, deque(maxlen=weapon_detector.window_frames))
            hit_window.append(True)
            if sum(hit_window) >= weapon_detector.frames_required:
                legacy_alert_keys.add(key)
        for key, hit_window in list(legacy_hits.items()):
            if key not in frame_seen_keys:
                hit_window.append(False)
                if not any(hit_window):
                    del legacy_hits[key]
    cap.release()
    weapon_detector.reset_camera(1, reset_ids=True)
    return {
        "video": str(video_path),
        "fps": fps,
        "frame_width_px": frame_width,
        "frame_height_px": frame_height,
        "total_frames": total_frames,
        "duration_s": round(total_frames / fps, 3) if fps else None,
        "frames_processed": frames,
        "model": str(model_path),
        "per_class_thresholds": weapon_detector.per_class_thresholds,
        "legacy_class_aware": {
            "candidate_frames_by_class": dict(legacy_counts),
            "alert_keys_by_holder_and_class": [
                {"holder_track_id": holder_id if holder_id >= 0 else None, "class_name": name}
                for holder_id, name in sorted(legacy_alert_keys)
            ],
        },
        "object_level": {
            "raw_candidates_by_source": dict(raw_counts),
            "candidate_frames_by_winner": dict(object_frame_counts),
            "unique_weapon_object_ids": len(object_labels),
            "alertable_object_ids": sorted(alert_object_ids),
            "labels_seen_per_object": {
                str(object_id): sorted(labels) for object_id, labels in sorted(object_labels.items())
            },
            "latest_vote_scores_per_object": {
                str(object_id): scores for object_id, scores in sorted(object_scores.items())
            },
        },
        "raw_candidates": raw_records,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--before-model", required=True, type=Path)
    parser.add_argument("--after-model", required=True, type=Path)
    parser.add_argument("--data", required=True, type=Path, help="Canonical YOLO data.yaml with an untouched test split")
    parser.add_argument("--video", required=True, type=Path)
    parser.add_argument("--out", default=str(ROOT / "docs" / "weapon_reconciliation_eval.json"))
    parser.add_argument("--confidence", type=float, default=0.25)
    parser.add_argument("--iou", type=float, default=0.5)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--max-frames", type=int)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--before-thresholds", type=Path)
    parser.add_argument("--after-thresholds", type=Path)
    args = parser.parse_args()

    def read_thresholds(path: Path | None) -> dict[str, float] | None:
        if path is None:
            return None
        data = json.loads(path.read_text(encoding="utf-8"))
        data = data.get("tuned_val_thresholds", data)
        return {
            canonicalize_class(str(name)) or str(name).lower(): float(value)
            for name, value in data.items()
        }

    before_thresholds = read_thresholds(args.before_thresholds)
    after_thresholds = read_thresholds(args.after_thresholds)
    device = select_device(args.device)
    detector = YoloDetector()
    pose = YoloPoseEstimator()
    hands = MediaPipeHandAnalyzer()
    before_images = evaluate_heldout_images(
        args.before_model, args.data, args.confidence, args.iou, args.imgsz, device
    )
    after_images = evaluate_heldout_images(
        args.after_model, args.data, args.confidence, args.iou, args.imgsz, device
    )
    before_video = evaluate_video(
        args.video, args.before_model, detector, pose, hands, args.max_frames, before_thresholds
    )
    after_video = evaluate_video(
        args.video, args.after_model, detector, pose, hands, args.max_frames, after_thresholds
    )
    report = {
        "evaluation": {
            "device": device,
            "heldout_confidence_threshold": args.confidence,
            "heldout_iou_threshold": args.iou,
            "video_ground_truth": "unlabelled; video results are detection/object-count diagnostics, not accuracy metrics",
        },
        "heldout_images": {
            "before": before_images,
            "after": after_images,
        },
        "video": {
            "before": before_video,
            "after": after_video,
        },
        "comparison": {
            "heldout_macro_f1": {
                "before": before_images["macro"]["f1"],
                "after": after_images["macro"]["f1"],
                "delta": round(after_images["macro"]["f1"] - before_images["macro"]["f1"], 4),
            },
            "gun_knife_confusion": {
                "before": before_images["gun_knife_confusion"],
                "after": after_images["gun_knife_confusion"],
            },
            "video_object_diagnostics": {
                "before_unique_weapon_objects": before_video["object_level"]["unique_weapon_object_ids"],
                "after_unique_weapon_objects": after_video["object_level"]["unique_weapon_object_ids"],
                "before_alertable_objects": len(before_video["object_level"]["alertable_object_ids"]),
                "after_alertable_objects": len(after_video["object_level"]["alertable_object_ids"]),
                "before_raw_candidates": sum(before_video["object_level"]["raw_candidates_by_source"].values()),
                "after_raw_candidates": sum(after_video["object_level"]["raw_candidates_by_source"].values()),
                "before_legacy_class_alert_keys": len(before_video["legacy_class_aware"]["alert_keys_by_holder_and_class"]),
                "after_legacy_class_alert_keys": len(after_video["legacy_class_aware"]["alert_keys_by_holder_and_class"]),
            },
        },
    }
    output = Path(args.out)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
