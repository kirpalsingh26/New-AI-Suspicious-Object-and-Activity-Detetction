"""Model Trainer service for SentinelAI.

Supports:
- Uploading videos/images with user descriptions, time ranges, and class labels.
- Frame-by-frame auto-suggested bounding boxes (local YOLO + optional Gemini).
- Mandatory human correction & approval before any frame is saved to Instant Memory or Training.
- A) Instant Memory: retrieve most relevant approved examples as references for Gemini.
- B) Real Training: build YOLO/action datasets including negatives, split STRICTLY by source video,
     train real weapon (Ultralytics YOLO) or action (scikit-learn) models with live progress,
     honest per-class counts & warnings, unseen comparison vs current model, user-approved
     activation (only if better), versioning, and rollback.
"""
from __future__ import annotations

import base64
import hashlib
import json
import logging
import shutil
import threading
import uuid
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import yaml
from pydantic import BaseModel, Field
from sqlalchemy.orm import Session

from app.core.config import PROJECT_ROOT, config_manager, env_settings
from app.db.database import SessionLocal
from app.db.models import TrainerFrameAnnotation, TrainerModelVersion, TrainerSample
from app.events.verifier.gemini_verifier import _blur_faces
from app.services.gemini_gateway import gemini_gateway

logger = logging.getLogger(__name__)

TRAINER_DIR = PROJECT_ROOT / "data" / "trainer"
UPLOADS_DIR = TRAINER_DIR / "uploads"
FRAMES_DIR = TRAINER_DIR / "frames"
DATASETS_DIR = TRAINER_DIR / "datasets"
CUSTOM_MODELS_DIR = PROJECT_ROOT / "ml" / "models" / "custom"

MIN_EXAMPLES_PER_CLASS_WARN = 10
MIN_VIDEOS_PER_TASK_TRAIN = 2
NEGATIVE_LABELS = {"normal", "negative", "no_weapon", "none", "background", "safe"}


def _ensure_dirs() -> None:
    for d in (UPLOADS_DIR, FRAMES_DIR, DATASETS_DIR, CUSTOM_MODELS_DIR):
        d.mkdir(parents=True, exist_ok=True)


def compute_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


class GeminiSuggestedBox(BaseModel):
    label: str = Field(description="Concise object/weapon class label (e.g., handgun, knife, bat, cell phone, person).")
    x1: float = Field(ge=0.0, le=1.0, description="Normalized left coordinate [0,1].")
    y1: float = Field(ge=0.0, le=1.0, description="Normalized top coordinate [0,1].")
    x2: float = Field(ge=0.0, le=1.0, description="Normalized right coordinate [0,1].")
    y2: float = Field(ge=0.0, le=1.0, description="Normalized bottom coordinate [0,1].")
    confidence: float = Field(default=0.5, ge=0.0, le=1.0)
    note: str = Field(default="")


class GeminiBoxSuggestionSchema(BaseModel):
    boxes: list[GeminiSuggestedBox] = Field(default_factory=list)
    note: str = Field(default="")


def split_samples_by_video(
    samples: list[dict[str, Any]],
    val_ratio: float = 0.25,
) -> tuple[set[int], set[int]]:
    """Deterministically split sample IDs so NO frames from the same video ever appear in both train & val."""
    ids = sorted({int(s["id"]) for s in samples})
    if len(ids) <= 1:
        return set(ids), set()
    # Preserve class diversity when possible by grouping by primary_label
    by_label: dict[str, list[int]] = {}
    for s in sorted(samples, key=lambda x: int(x["id"])):
        by_label.setdefault(str(s.get("primary_label") or "unknown").lower(), []).append(int(s["id"]))

    train_ids: set[int] = set()
    val_ids: set[int] = set()
    for _lbl, group in sorted(by_label.items()):
        if len(group) == 1:
            train_ids.add(group[0])
        else:
            n_val = max(1, int(round(len(group) * val_ratio)))
            n_val = min(n_val, len(group) - 1)
            for sid in group[-n_val:]:
                val_ids.add(sid)
            for sid in group[:-n_val]:
                train_ids.add(sid)

    # Guarantee at least 1 val sample if >= 2 samples exist
    if not val_ids and len(ids) >= 2:
        moved = ids[-1]
        train_ids.discard(moved)
        val_ids.add(moved)
    return train_ids, val_ids


def _normalize_box_to_yolo(box: dict[str, Any]) -> tuple[float, float, float, float] | None:
    try:
        x1 = max(0.0, min(1.0, float(box["x1"])))
        y1 = max(0.0, min(1.0, float(box["y1"])))
        x2 = max(0.0, min(1.0, float(box["x2"])))
        y2 = max(0.0, min(1.0, float(box["y2"])))
    except Exception:
        return None
    if x2 <= x1 + 1e-3 or y2 <= y1 + 1e-3:
        return None
    cx = (x1 + x2) * 0.5
    cy = (y1 + y2) * 0.5
    bw = x2 - x1
    bh = y2 - y1
    return cx, cy, bw, bh


def _encode_file_data_url(path: Path, max_dim: int = 720) -> str:
    if not path.exists():
        return ""
    img = cv2.imread(str(path))
    if img is None:
        return ""
    h, w = img.shape[:2]
    scale = min(1.0, max_dim / max(1, max(h, w)))
    if scale < 1.0:
        img = cv2.resize(img, (int(w * scale), int(h * scale)))
    ok, buf = cv2.imencode(".jpg", img, [int(cv2.IMWRITE_JPEG_QUALITY), 80])
    if not ok:
        return ""
    return "data:image/jpeg;base64," + base64.b64encode(buf.tobytes()).decode("ascii")


def _extract_action_features(frame: np.ndarray, pm: Any) -> dict[str, float]:
    """Extract compact numeric features from local detector/pose/hands for action classifier training."""
    h, w = frame.shape[:2]
    dets = pm.detector.detect(frame) if pm and getattr(pm, "detector", None) else []
    persons = [d for d in dets if d.class_name.lower() == "person"]
    phones = [d for d in dets if d.class_name.lower() in {"cell phone", "remote"}]
    # Basic image statistics + detection summaries (reproducible offline, zero fake values)
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    person_area_ratio = 0.0
    if persons:
        p = max(persons, key=lambda d: (d.bbox[2] - d.bbox[0]) * (d.bbox[3] - d.bbox[1]))
        person_area_ratio = ((p.bbox[2] - p.bbox[0]) * (p.bbox[3] - p.bbox[1])) / max(1.0, float(w * h))
    return {
        "person_count": float(len(persons)),
        "total_detections": float(len(dets)),
        "phone_count": float(len(phones)),
        "person_area_ratio": round(float(person_area_ratio), 4),
        "brightness_mean": round(float(np.mean(gray)) / 255.0, 4),
        "brightness_std": round(float(np.std(gray)) / 255.0, 4),
    }


def _suggest_boxes_gemini(
    frame: np.ndarray,
    sample_label: str,
    description: str,
    gemini_verifier: Any,
) -> tuple[list[dict[str, Any]], str]:
    gw = getattr(gemini_verifier, "gateway", None) if gemini_verifier is not None else None
    if gw is None:
        gw = gemini_gateway

    cfg = config_manager.get("models.gemini_verifier", {}) or {}
    model_id = str(cfg.get("model", "gemini-3.8-flash"))
    blur_before = bool(cfg.get("blur_faces_before_upload", True))
    proc = _blur_faces(frame) if blur_before else frame
    ok, buf = cv2.imencode(".jpg", proc, [int(cv2.IMWRITE_JPEG_QUALITY), 82])
    if not ok:
        return [], "AI unavailable (image encode failed)"

    from google.genai import types

    prompt = (
        "Suggest normalized bounding boxes [x1,y1,x2,y2] in [0,1] for weapons or relevant objects in this training frame.\n"
        f"User note: label='{sample_label}', description='{description[:300]}'.\n"
        "Rules:\n"
        "- Only draw boxes around visibly present objects/weapons; return empty list if normal/no weapon.\n"
        "- Do NOT identify individuals or infer demographics.\n"
        "- Return valid JSON matching the schema."
    )
    gw_res = gw.generate_json(
        purpose="trainer_suggest",
        contents=[prompt, types.Part.from_bytes(data=buf.tobytes(), mime_type="image/jpeg")],
        response_schema=GeminiBoxSuggestionSchema,
        model=model_id,
        temperature=0.1,
        timeout_seconds=20,
        max_requests=1,
        allow_retry=False,
    )
    if not gw_res.ok:
        return [], f"AI unavailable ({gw_res.reason})"

    parsed = GeminiBoxSuggestionSchema.model_validate_json(gw_res.text)
    boxes = []
    for b in parsed.boxes:
        if b.x2 > b.x1 and b.y2 > b.y1:
            boxes.append({
                "label": b.label.strip().lower(),
                "x1": round(float(b.x1), 4),
                "y1": round(float(b.y1), 4),
                "x2": round(float(b.x2), 4),
                "y2": round(float(b.y2), 4),
                "confidence": round(float(b.confidence), 3),
                "source": "gemini",
                "note": b.note,
            })
    return boxes, parsed.note or "Gemini suggestions ready (review required)"


class ModelTrainerService:
    def __init__(self, pipeline_manager: Any) -> None:
        self.pm = pipeline_manager
        self._lock = threading.Lock()
        self._jobs: dict[str, dict[str, Any]] = {}
        _ensure_dirs()

    def get_job(self, job_id: str) -> dict[str, Any] | None:
        with self._lock:
            j = self._jobs.get(job_id)
            return dict(j) if j else None

    def list_jobs(self) -> list[dict[str, Any]]:
        with self._lock:
            return [dict(j) for j in sorted(self._jobs.values(), key=lambda x: x["started_at"], reverse=True)[:20]]

    def _update_job(self, job_id: str, **fields: Any) -> None:
        with self._lock:
            j = self._jobs.get(job_id)
            if j:
                j.update(fields)

    # ── A) Instant Memory ──────────────────────────────────────────────
    def get_memory_refs(self, query_text: str = "", limit: int = 3) -> list[dict[str, Any]]:
        """Retrieve most relevant APPROVED examples from SQLite to pass to Gemini as references."""
        db = SessionLocal()
        try:
            rows = (
                db.query(TrainerFrameAnnotation)
                .join(TrainerSample, TrainerFrameAnnotation.sample_id == TrainerSample.id)
                .filter(
                    TrainerFrameAnnotation.approved.is_(True),
                    TrainerFrameAnnotation.include_in_memory.is_(True),
                )
                .order_by(TrainerFrameAnnotation.approved_at.desc())
                .limit(60)
                .all()
            )
            if not rows:
                return []

            q_tokens = {tok for tok in (query_text or "").lower().split() if len(tok) >= 3}

            def _score(ann: TrainerFrameAnnotation) -> tuple[int, float]:
                txt = f"{ann.label} {ann.sample.description if ann.sample else ''} {ann.gemini_note}".lower()
                overlap = sum(1 for t in q_tokens if t in txt)
                ts = ann.approved_at.timestamp() if ann.approved_at else 0.0
                return overlap, ts

            ranked = sorted(rows, key=_score, reverse=True)[: max(1, min(6, limit))]
            refs: list[dict[str, Any]] = []
            for ann in ranked:
                img_bytes: bytes | None = None
                p = Path(ann.image_path)
                if p.exists():
                    img = cv2.imread(str(p))
                    if img is not None:
                        img = _blur_faces(img)
                        h, w = img.shape[:2]
                        scale = min(1.0, 512 / max(1, max(h, w)))
                        if scale < 1.0:
                            img = cv2.resize(img, (int(w * scale), int(h * scale)))
                        ok, buf = cv2.imencode(".jpg", img, [int(cv2.IMWRITE_JPEG_QUALITY), 75])
                        if ok:
                            img_bytes = buf.tobytes()
                refs.append({
                    "annotation_id": ann.id,
                    "sample_id": ann.sample_id,
                    "label": ann.label,
                    "description": (ann.sample.description if ann.sample else "")[:200],
                    "boxes_count": len(ann.approved_boxes_json or []),
                    "is_negative": ann.is_negative,
                    "image_bytes": img_bytes,
                })
            return refs
        except Exception:
            return []
        finally:
            db.close()

    # ── Stats & Warnings ───────────────────────────────────────────────
    def get_stats(self, db: Session) -> dict[str, Any]:
        samples = db.query(TrainerSample).all()
        anns = db.query(TrainerFrameAnnotation).all()
        approved = [a for a in anns if a.approved]
        pending = [a for a in anns if not a.approved and a.approval_status == "pending_review"]
        class_counts = Counter(a.label.lower() for a in approved)
        videos_per_class: dict[str, set[int]] = {}
        for a in approved:
            videos_per_class.setdefault(a.label.lower(), set()).add(int(a.sample_id))

        warnings: list[str] = []
        if not approved:
            warnings.append("No approved training frames yet. Review and approve auto-suggested boxes before training.")
        for cls, cnt in sorted(class_counts.items()):
            nv = len(videos_per_class.get(cls, set()))
            if cnt < MIN_EXAMPLES_PER_CLASS_WARN:
                warnings.append(f"Class '{cls}' has only {cnt} approved example(s) (recommend at least {MIN_EXAMPLES_PER_CLASS_WARN}).")
            if nv < MIN_VIDEOS_PER_TASK_TRAIN:
                warnings.append(f"Class '{cls}' comes from only {nv} video/image (need >= {MIN_VIDEOS_PER_TASK_TRAIN} for leak-free train/val split).")
        neg_cnt = sum(1 for a in approved if a.is_negative or a.label.lower() in NEGATIVE_LABELS)
        if approved and neg_cnt == 0:
            warnings.append("No negative (normal / no-weapon) examples approved yet — add negatives to reduce false alarms.")

        return {
            "total_samples": len(samples),
            "approved_frames": len(approved),
            "pending_frames": len(pending),
            "approved_videos": len({a.sample_id for a in approved}),
            "negatives_count": neg_cnt,
            "examples_per_class": dict(sorted(class_counts.items())),
            "sources_per_class": {k: len(v) for k, v in sorted(videos_per_class.items())},
            "memory_count": sum(1 for a in approved if a.include_in_memory),
            "warnings": warnings,
        }

    # ── Auto-suggest boxes (Local + Optional Gemini, Draft Only!) ─────
    def suggest_frames_for_sample(
        self,
        db: Session,
        sample: TrainerSample,
        max_frames: int = 8,
        use_gemini: bool = True,
    ) -> list[dict[str, Any]]:
        _ensure_dirs()
        src = Path(sample.file_path)
        if not src.exists():
            raise FileNotFoundError(f"Sample file not found: {src}")

        sample_frame_dir = FRAMES_DIR / f"sample_{sample.id}"
        sample_frame_dir.mkdir(parents=True, exist_ok=True)

        extracted: list[tuple[int, float, np.ndarray]] = []
        if sample.media_type == "image":
            img = cv2.imread(str(src))
            if img is None:
                raise ValueError("Cannot decode image file.")
            extracted.append((0, 0.0, img))
        else:
            cap = cv2.VideoCapture(str(src))
            if not cap.isOpened():
                raise ValueError("Cannot open video file.")
            try:
                fps = float(cap.get(cv2.CAP_PROP_FPS) or 30.0)
                total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
                target_idxs: list[int] = []
                ranges = sample.time_ranges_json or []
                if ranges:
                    per_range = max(1, max_frames // len(ranges))
                    for r in ranges:
                        s_fi = max(0, int(float(r.get("start_s", 0.0)) * fps))
                        e_fi = min(max(0, total - 1), int(float(r.get("end_s", sample.duration_s)) * fps))
                        if e_fi >= s_fi:
                            idxs = np.linspace(s_fi, e_fi, num=min(per_range, e_fi - s_fi + 1), dtype=int)
                            target_idxs.extend(int(i) for i in idxs)
                if not target_idxs and total > 0:
                    target_idxs = [int(i) for i in np.linspace(0, total - 1, num=min(max_frames, total), dtype=int)]
                target_idxs = sorted(set(target_idxs))[:max_frames]
                for fi in target_idxs:
                    cap.set(cv2.CAP_PROP_POS_FRAMES, fi)
                    ok, fr = cap.read()
                    if ok and fr is not None:
                        extracted.append((fi, round(fi / max(1e-3, fps), 2), fr))
            finally:
                cap.release()

        created: list[TrainerFrameAnnotation] = []
        for fi, t_s, frame in extracted:
            fh, fw = frame.shape[:2]
            out_img = sample_frame_dir / f"f_{fi:06d}.jpg"
            cv2.imwrite(str(out_img), frame, [int(cv2.IMWRITE_JPEG_QUALITY), 88])

            suggested_boxes: list[dict[str, Any]] = []
            sources_used: list[str] = ["local"]

            # Local weapon suggestions (draft only)
            raw_ws: list[dict[str, Any]] = []
            if self.pm and getattr(self.pm, "detector", None) and getattr(self.pm, "weapons", None):
                try:
                    dets = self.pm.detector.detect(frame)
                    self.pm.weapons.detect(frame, dets, [], camera_id=-(sample.id * 1000 + fi + 1), raw_out=raw_ws)
                    self.pm.weapons.reset_camera(-(sample.id * 1000 + fi + 1), reset_ids=True)
                except Exception:
                    raw_ws = []

            for w in raw_ws:
                bbox = w.get("bbox") or []
                if len(bbox) == 4:
                    suggested_boxes.append({
                        "label": str(w.get("canonical_class") or w.get("class_name") or sample.primary_label).lower(),
                        "x1": round(max(0.0, min(1.0, float(bbox[0]) / max(1, fw))), 4),
                        "y1": round(max(0.0, min(1.0, float(bbox[1]) / max(1, fh))), 4),
                        "x2": round(max(0.0, min(1.0, float(bbox[2]) / max(1, fw))), 4),
                        "y2": round(max(0.0, min(1.0, float(bbox[3]) / max(1, fh))), 4),
                        "confidence": round(float(w.get("confidence", 0.0)), 3),
                        "source": "local",
                    })

            gemini_note = ""
            # Cap trainer auto-suggest to at most 1 Gemini call per click to protect RPM/RPD
            if use_gemini and len(created) == 0:
                g_boxes, g_note = _suggest_boxes_gemini(
                    frame,
                    sample_label=sample.primary_label,
                    description=sample.description,
                    gemini_verifier=getattr(self.pm, "gemini_verifier", None),
                )
                gemini_note = g_note
                if g_boxes:
                    suggested_boxes.extend(g_boxes)
                    sources_used.append("gemini")

            feats = _extract_action_features(frame, self.pm)
            # Pick range label if timestamp falls inside a marked time range
            lbl = sample.primary_label.lower()
            for r in (sample.time_ranges_json or []):
                if float(r.get("start_s", -1)) <= t_s <= float(r.get("end_s", -1)):
                    if r.get("label"):
                        lbl = str(r["label"]).strip().lower()
                        break

            # ALWAYS save as pending_review / approved=False until user corrects & approves!
            existing = (
                db.query(TrainerFrameAnnotation)
                .filter(TrainerFrameAnnotation.sample_id == sample.id, TrainerFrameAnnotation.frame_idx == fi)
                .first()
            )
            if existing:
                if not existing.approved:
                    existing.suggested_boxes_json = suggested_boxes
                    existing.features_json = feats
                    existing.gemini_note = gemini_note
                    existing.suggestion_source = "+".join(sources_used)
                created.append(existing)
            else:
                ann = TrainerFrameAnnotation(
                    sample_id=sample.id,
                    frame_idx=fi,
                    time_s=t_s,
                    image_path=str(out_img),
                    label=lbl,
                    is_negative=(sample.is_negative or lbl in NEGATIVE_LABELS),
                    suggested_boxes_json=suggested_boxes,
                    approved_boxes_json=[],
                    features_json=feats,
                    gemini_note=gemini_note,
                    suggestion_source="+".join(sources_used),
                    approval_status="pending_review",
                    approved=False,
                    include_in_memory=True,
                )
                db.add(ann)
                created.append(ann)

        sample.status = "suggested"
        db.commit()
        return [self.serialize_annotation(a) for a in created]

    def serialize_annotation(self, a: TrainerFrameAnnotation, include_image: bool = True) -> dict[str, Any]:
        return {
            "id": a.id,
            "sample_id": a.sample_id,
            "frame_idx": a.frame_idx,
            "time_s": a.time_s,
            "label": a.label,
            "is_negative": a.is_negative,
            "suggested_boxes": a.suggested_boxes_json or [],
            "approved_boxes": a.approved_boxes_json or [],
            "features": a.features_json or {},
            "gemini_note": a.gemini_note,
            "suggestion_source": a.suggestion_source,
            "approval_status": a.approval_status,
            "approved": a.approved,
            "approved_by": a.approved_by,
            "approved_at": a.approved_at.isoformat() if a.approved_at else None,
            "include_in_memory": a.include_in_memory,
            "image_data_url": _encode_file_data_url(Path(a.image_path)) if include_image else "",
        }

    # ── B) Dataset Builder (Approved Only, Negatives Included, Split by Video!) ──
    def build_dataset(self, db: Session, task_type: str = "weapon") -> dict[str, Any]:
        _ensure_dirs()
        approved = (
            db.query(TrainerFrameAnnotation)
            .join(TrainerSample, TrainerFrameAnnotation.sample_id == TrainerSample.id)
            .filter(TrainerFrameAnnotation.approved.is_(True))
            .all()
        )
        if not approved:
            raise ValueError("No approved frames available. Correct and approve boxes before building a dataset.")

        sample_map: dict[int, dict[str, Any]] = {}
        for a in approved:
            s = a.sample
            sample_map[a.sample_id] = {"id": a.sample_id, "primary_label": s.primary_label if s else a.label}

        train_sids, val_sids = split_samples_by_video(list(sample_map.values()), val_ratio=0.25)

        classes = sorted({
            str(b.get("label") or a.label).strip().lower()
            for a in approved
            if not a.is_negative
            for b in (a.approved_boxes_json or [])
            if str(b.get("label") or a.label).strip().lower() not in NEGATIVE_LABELS
        })
        if task_type == "action" or not classes:
            classes = sorted({a.label.strip().lower() for a in approved if a.label.strip()})
        cls_to_idx = {c: i for i, c in enumerate(classes)}

        ver = f"ds_{task_type}_{datetime.now(timezone.utc).strftime('%Y%m%d_%H%M%S')}"
        ds_root = DATASETS_DIR / ver
        for split in ("train", "val"):
            (ds_root / "images" / split).mkdir(parents=True, exist_ok=True)
            (ds_root / "labels" / split).mkdir(parents=True, exist_ok=True)

        train_count = 0
        val_count = 0
        neg_count = 0
        for a in approved:
            src_img = Path(a.image_path)
            if not src_img.exists():
                continue
            split = "val" if a.sample_id in val_sids else "train"
            stem = f"s{a.sample_id}_f{a.frame_idx:06d}"
            shutil.copy2(src_img, ds_root / "images" / split / f"{stem}.jpg")

            lines: list[str] = []
            if a.is_negative or a.label.lower() in NEGATIVE_LABELS:
                neg_count += 1
            else:
                for b in (a.approved_boxes_json or []):
                    b_lbl = str(b.get("label") or a.label).strip().lower()
                    if b_lbl not in cls_to_idx:
                        continue
                    yolo_box = _normalize_box_to_yolo(b)
                    if yolo_box:
                        cx, cy, bw, bh = yolo_box
                        lines.append(f"{cls_to_idx[b_lbl]} {cx:.6f} {cy:.6f} {bw:.6f} {bh:.6f}")

            (ds_root / "labels" / split / f"{stem}.txt").write_text("\n".join(lines), encoding="utf-8")
            if split == "val":
                val_count += 1
            else:
                train_count += 1

        yaml_data = {
            "path": str(ds_root.resolve()),
            "train": "images/train",
            "val": "images/val" if val_count > 0 else "images/train",
            "nc": len(classes),
            "names": {i: c for i, c in enumerate(classes)},
        }
        (ds_root / "data.yaml").write_text(yaml.safe_dump(yaml_data, sort_keys=False), encoding="utf-8")
        meta = {
            "dataset_version": ver,
            "task_type": task_type,
            "path": str(ds_root),
            "data_yaml": str(ds_root / "data.yaml"),
            "classes": classes,
            "train_frames": train_count,
            "val_frames": val_count,
            "negatives_count": neg_count,
            "train_video_ids": sorted(train_sids),
            "val_video_ids": sorted(val_sids),
            "overlap_videos": sorted(train_sids & val_sids),  # ALWAYS []
        }
        (ds_root / "metadata.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
        return meta

    # ── B) Real Training Job (Weapon YOLO or Action scikit-learn) ──────
    def start_training(self, task_type: str = "action", epochs: int = 5) -> dict[str, Any]:
        job_id = f"TRN-{uuid.uuid4().hex[:8].upper()}"
        job = {
            "job_id": job_id,
            "task_type": task_type,
            "status": "running",
            "progress_pct": 5,
            "stage": "Validating approved dataset…",
            "epochs": max(1, min(50, int(epochs))),
            "model_version_id": None,
            "version_tag": None,
            "metrics": None,
            "error": None,
            "started_at": datetime.now(timezone.utc).isoformat(),
            "completed_at": None,
        }
        with self._lock:
            self._jobs[job_id] = job
        threading.Thread(target=self._run_training, args=(job_id, task_type, job["epochs"]), daemon=True).start()
        return dict(job)

    def _run_training(self, job_id: str, task_type: str, epochs: int) -> None:
        db = SessionLocal()
        try:
            ds_meta = self.build_dataset(db, task_type=task_type)
            if len(ds_meta["train_video_ids"]) + len(ds_meta["val_video_ids"]) < MIN_VIDEOS_PER_TASK_TRAIN:
                self._update_job(
                    job_id,
                    status="error",
                    stage="Not enough distinct videos/images",
                    error=f"Need at least {MIN_VIDEOS_PER_TASK_TRAIN} approved videos/images to split train and unseen validation cleanly.",
                )
                return

            self._update_job(job_id, progress_pct=20, stage=f"Dataset built ({ds_meta['dataset_version']}). Training {task_type} model…")
            ver_tag = f"{task_type}_{datetime.now(timezone.utc).strftime('%Y%m%d_%H%M%S')}"

            if task_type == "weapon":
                metrics, model_path, base_model = self._train_weapon_yolo(job_id, ds_meta, ver_tag, epochs)
            else:
                metrics, model_path, base_model = self._train_action_sklearn(db, job_id, ds_meta, ver_tag)

            rec = TrainerModelVersion(
                task_type=task_type,
                version_tag=ver_tag,
                file_path=str(model_path),
                base_model=base_model,
                dataset_version=ds_meta["dataset_version"],
                status="trained",
                metrics_json=metrics,
                classes_json=ds_meta["classes"],
                split_summary_json={
                    "train_frames": ds_meta["train_frames"],
                    "val_frames": ds_meta["val_frames"],
                    "train_video_ids": ds_meta["train_video_ids"],
                    "val_video_ids": ds_meta["val_video_ids"],
                    "negatives_count": ds_meta["negatives_count"],
                },
            )
            db.add(rec)
            db.commit()
            db.refresh(rec)
            self._update_job(
                job_id,
                status="completed",
                progress_pct=100,
                stage=f"Training complete ({ver_tag})",
                model_version_id=rec.id,
                version_tag=ver_tag,
                metrics=metrics,
                completed_at=datetime.now(timezone.utc).isoformat(),
            )
        except Exception as exc:
            logger.exception("Trainer job %s failed", job_id)
            self._update_job(
                job_id,
                status="error",
                stage="Training failed",
                error=str(exc),
                completed_at=datetime.now(timezone.utc).isoformat(),
            )
        finally:
            db.close()

    def _train_weapon_yolo(
        self,
        job_id: str,
        ds_meta: dict[str, Any],
        ver_tag: str,
        epochs: int,
    ) -> tuple[dict[str, Any], Path, str]:
        from ultralytics import YOLO

        base_path = config_manager.resolve_path(str(config_manager.get("models.weapons.path", "ml/models/weapons_retrained.pt")))
        if not base_path.exists():
            base_path = config_manager.resolve_path("ml/models/yolo11n.pt")
        model = YOLO(str(base_path))
        self._update_job(job_id, progress_pct=35, stage=f"Fine-tuning YOLO from {base_path.name} ({epochs} epochs)…")
        run_dir = TRAINER_DIR / "runs"
        run_dir.mkdir(parents=True, exist_ok=True)
        res = model.train(
            data=ds_meta["data_yaml"],
            epochs=epochs,
            imgsz=416,
            project=str(run_dir),
            name=ver_tag,
            exist_ok=True,
            verbose=False,
        )
        best_pt = Path(res.save_dir) / "weights" / "best.pt"
        if not best_pt.exists():
            best_pt = Path(res.save_dir) / "weights" / "last.pt"
        dest_pt = CUSTOM_MODELS_DIR / f"{ver_tag}.pt"
        shutil.copy2(best_pt, dest_pt)

        metrics_dict = getattr(res, "results_dict", {}) or {}
        metrics = {
            "primary_metric": "mAP50",
            "mAP50": round(float(metrics_dict.get("metrics/mAP50(B)", 0.0)), 4),
            "mAP50_95": round(float(metrics_dict.get("metrics/mAP50-95(B)", 0.0)), 4),
            "precision": round(float(metrics_dict.get("metrics/precision(B)", 0.0)), 4),
            "recall": round(float(metrics_dict.get("metrics/recall(B)", 0.0)), 4),
            "epochs": epochs,
        }
        return metrics, dest_pt, base_path.name

    def _train_action_sklearn(
        self,
        db: Session,
        job_id: str,
        ds_meta: dict[str, Any],
        ver_tag: str,
    ) -> tuple[dict[str, Any], Path, str]:
        import joblib
        from sklearn.linear_model import LogisticRegression
        from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score
        from sklearn.pipeline import Pipeline
        from sklearn.preprocessing import StandardScaler

        approved = db.query(TrainerFrameAnnotation).filter(TrainerFrameAnnotation.approved.is_(True)).all()
        train_sids = set(ds_meta["train_video_ids"])
        val_sids = set(ds_meta["val_video_ids"])

        feat_keys = ["person_count", "total_detections", "phone_count", "person_area_ratio", "brightness_mean", "brightness_std"]

        def _vec(a: TrainerFrameAnnotation) -> list[float]:
            f = a.features_json or {}
            return [float(f.get(k, 0.0)) for k in feat_keys]

        X_train, y_train, X_val, y_val = [], [], [], []
        for a in approved:
            lbl = "normal" if a.is_negative else a.label.strip().lower()
            if a.sample_id in val_sids:
                X_val.append(_vec(a))
                y_val.append(lbl)
            else:
                X_train.append(_vec(a))
                y_train.append(lbl)

        unique_train_classes = sorted(set(y_train))
        if len(unique_train_classes) < 2:
            raise ValueError(
                f"Action training needs at least 2 distinct classes in the training split (got: {unique_train_classes})."
            )

        self._update_job(job_id, progress_pct=60, stage="Fitting action classifier on approved video-split features…")
        clf = Pipeline([("scaler", StandardScaler()), ("lr", LogisticRegression(max_iter=500))])
        clf.fit(X_train, y_train)

        if X_val:
            preds = clf.predict(X_val)
            metrics = {
                "primary_metric": "f1_macro",
                "accuracy": round(float(accuracy_score(y_val, preds)), 4),
                "precision_macro": round(float(precision_score(y_val, preds, average="macro", zero_division=0)), 4),
                "recall_macro": round(float(recall_score(y_val, preds, average="macro", zero_division=0)), 4),
                "f1_macro": round(float(f1_score(y_val, preds, average="macro", zero_division=0)), 4),
                "val_samples": len(y_val),
                "train_samples": len(y_train),
            }
        else:
            metrics = {
                "primary_metric": "f1_macro",
                "accuracy": None,
                "precision_macro": None,
                "recall_macro": None,
                "f1_macro": None,
                "val_samples": 0,
                "train_samples": len(y_train),
                "note": "No separate unseen validation split available.",
            }

        dest = CUSTOM_MODELS_DIR / f"{ver_tag}.joblib"
        joblib.dump({"pipeline": clf, "feature_keys": feat_keys, "classes": unique_train_classes}, dest)
        return metrics, dest, "sklearn_logreg_features"

    # ── Compare / Activate (only if approved AND better) / Rollback ────
    def compare_with_current(self, db: Session, model_id: int) -> dict[str, Any]:
        cand = db.query(TrainerModelVersion).filter(TrainerModelVersion.id == model_id).first()
        if not cand:
            raise ValueError("Model version not found")

        current = (
            db.query(TrainerModelVersion)
            .filter(
                TrainerModelVersion.task_type == cand.task_type,
                TrainerModelVersion.status == "active",
                TrainerModelVersion.id != cand.id,
            )
            .order_by(TrainerModelVersion.activated_at.desc())
            .first()
        )
        pm = str((cand.metrics_json or {}).get("primary_metric") or ("mAP50" if cand.task_type == "weapon" else "f1_macro"))
        cand_score = (cand.metrics_json or {}).get(pm)

        if current is None:
            comp = {
                "metric": pm,
                "candidate_version": cand.version_tag,
                "candidate_score": cand_score,
                "current_version": None,
                "current_score": None,
                "delta": None,
                "is_better": cand_score is not None,
                "note": "No previous custom active model for this task.",
            }
        else:
            curr_score = (current.metrics_json or {}).get(pm)
            if cand_score is None or curr_score is None:
                is_better = False
                delta = None
                note = "Cannot compare — missing unseen validation metric."
            else:
                delta = round(float(cand_score) - float(curr_score), 4)
                is_better = float(cand_score) > float(curr_score)
                note = (
                    f"Candidate improved {pm} by +{delta:.4f}."
                    if is_better
                    else f"Candidate did NOT beat current model ({cand_score:.4f} vs {curr_score:.4f})."
                )
            comp = {
                "metric": pm,
                "candidate_version": cand.version_tag,
                "candidate_score": cand_score,
                "current_version": current.version_tag,
                "current_score": curr_score,
                "delta": delta,
                "is_better": is_better,
                "note": note,
            }

        cand.comparison_json = comp
        db.commit()
        return comp

    def activate_model(self, db: Session, model_id: int, user_approved: bool) -> TrainerModelVersion:
        if not user_approved:
            raise ValueError("Explicit user approval (user_approved=true) is required to activate a model.")
        cand = db.query(TrainerModelVersion).filter(TrainerModelVersion.id == model_id).first()
        if not cand:
            raise ValueError("Model version not found")
        comp = cand.comparison_json or self.compare_with_current(db, model_id)
        if not comp.get("is_better", False):
            raise ValueError(
                f"Refusing to activate {cand.version_tag}: it is not better than the active model ({comp.get('note', '')})."
            )

        prev_active = (
            db.query(TrainerModelVersion)
            .filter(TrainerModelVersion.task_type == cand.task_type, TrainerModelVersion.status == "active")
            .all()
        )
        for p in prev_active:
            p.status = "archived"

        cand.status = "active"
        cand.activated_at = datetime.now(timezone.utc)
        self._apply_active_path(cand)
        db.commit()
        db.refresh(cand)
        return cand

    def rollback_model(self, db: Session, model_id: int) -> TrainerModelVersion:
        target = db.query(TrainerModelVersion).filter(TrainerModelVersion.id == model_id).first()
        if not target:
            raise ValueError("Model version not found")
        if not Path(target.file_path).exists():
            raise ValueError(f"Model file missing on disk: {target.file_path}")
        actives = (
            db.query(TrainerModelVersion)
            .filter(TrainerModelVersion.task_type == target.task_type, TrainerModelVersion.status == "active")
            .all()
        )
        for a in actives:
            if a.id != target.id:
                a.status = "archived"
        target.status = "active"
        target.activated_at = datetime.now(timezone.utc)
        self._apply_active_path(target)
        db.commit()
        db.refresh(target)
        return target

    def _apply_active_path(self, ver: TrainerModelVersion) -> None:
        rel_path = ver.file_path
        try:
            rel_path = str(Path(ver.file_path).resolve().relative_to(PROJECT_ROOT.resolve()))
        except Exception:
            pass
        if ver.task_type == "weapon":
            config_manager.update({"models": {"weapons": {"path": rel_path}}})
        else:
            config_manager.update({"models": {"actions": {"model_path": rel_path}}})
