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
from app.db.models import TrainerFillBatch, TrainerFrameAnnotation, TrainerModelVersion, TrainerSample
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


class TrainerTestEstimateSchema(BaseModel):
    verdict: str = Field(
        description="Best estimate of what is happening or held in the test video/image; use 'not sure' if unclear or ambiguous."
    )
    confidence: float = Field(ge=0.0, le=1.0, description="Confidence 0.0-1.0 based strictly on visible pixels.")
    labels: list[str] = Field(default_factory=list, description="Concise object/action labels observed.")
    reason: str = Field(description="Short factual explanation citing visible evidence and any helpful reference example.")
    unsure: bool = Field(default=False, description="True if occluded, blurry, or ambiguous.")


def compute_frame_fingerprint(frame: np.ndarray) -> dict[str, Any]:
    """Compute a compact perceptual fingerprint (64-bit dHash + normalized HSV histogram).

    Survives re-encoding, resizing, compression, and trimming without external ML dependencies.
    """
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    small = cv2.resize(gray, (9, 8), interpolation=cv2.INTER_AREA)
    diff = small[:, 1:] > small[:, :-1]
    bits = 0
    for b in diff.flatten():
        bits = (bits << 1) | int(bool(b))
    dhash_hex = f"{bits:016x}"

    hsv = cv2.cvtColor(cv2.resize(frame, (160, 120), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2HSV)
    hist = cv2.calcHist([hsv], [0, 1, 2], None, [8, 8, 4], [0, 180, 0, 256, 0, 256]).flatten()
    norm = float(np.linalg.norm(hist))
    if norm > 1e-9:
        hist = hist / norm
    hsv_vec = [round(float(x), 4) for x in hist]
    return {"dhash": dhash_hex, "hsv": hsv_vec}


def frame_similarity(fp_a: dict[str, Any] | None, fp_b: dict[str, Any] | None) -> float:
    """Return perceptual similarity in [0.0, 1.0] combining dHash (65%) and HSV cosine (35%)."""
    if not fp_a or not fp_b:
        return 0.0
    try:
        ha = int(str(fp_a.get("dhash", "0")), 16)
        hb = int(str(fp_b.get("dhash", "0")), 16)
        hamming = bin(ha ^ hb).count("1")
        dhash_sim = max(0.0, 1.0 - (hamming / 64.0))
    except Exception:
        dhash_sim = 0.0

    va = fp_a.get("hsv")
    vb = fp_b.get("hsv")
    if isinstance(va, list) and isinstance(vb, list) and len(va) == len(vb) and len(va) > 0:
        a = np.asarray(va, dtype=np.float32)
        b = np.asarray(vb, dtype=np.float32)
        denom = float(np.linalg.norm(a) * np.linalg.norm(b))
        hsv_sim = max(0.0, min(1.0, float(np.dot(a, b) / denom))) if denom > 1e-9 else 0.0
    else:
        hsv_sim = dhash_sim
    return round(0.65 * dhash_sim + 0.35 * hsv_sim, 4)


def _encode_cv_data_url(frame: np.ndarray, max_dim: int = 720, quality: int = 82) -> str:
    h, w = frame.shape[:2]
    scale = min(1.0, max_dim / max(1, max(h, w)))
    img = cv2.resize(frame, (int(w * scale), int(h * scale))) if scale < 1.0 else frame
    ok, buf = cv2.imencode(".jpg", img, [int(cv2.IMWRITE_JPEG_QUALITY), quality])
    if not ok:
        return ""
    return "data:image/jpeg;base64," + base64.b64encode(buf.tobytes()).decode("ascii")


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
                    file_sha256=sample.file_sha256,
                    frame_idx=fi,
                    time_s=t_s,
                    image_path=str(out_img),
                    label=lbl,
                    labels_json=[lbl],
                    note="",
                    fingerprint_json=compute_frame_fingerprint(frame),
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
        labels = list(a.labels_json or [])
        if not labels and a.label:
            labels = [a.label]
        return {
            "id": a.id,
            "sample_id": a.sample_id,
            "file_sha256": a.file_sha256 or (a.sample.file_sha256 if a.sample else ""),
            "frame_idx": a.frame_idx,
            "time_s": a.time_s,
            "label": a.label,
            "labels": labels,
            "note": a.note or "",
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
            "has_fingerprint": bool(a.fingerprint_json),
            "image_data_url": _encode_file_data_url(Path(a.image_path)) if include_image else "",
        }

    # ── Frame-by-Frame Teaching (Autosave, Edit, Delete, Range, Copy Prev) ──
    def extract_sample_frame(self, sample: TrainerSample, frame_idx: int) -> tuple[np.ndarray, float, float, int]:
        src = Path(sample.file_path)
        if not src.exists():
            raise FileNotFoundError(f"Sample file not found: {src}")
        if sample.media_type == "image":
            img = cv2.imread(str(src))
            if img is None:
                raise ValueError("Cannot decode image file.")
            return img, 0.0, 1.0, 1

        cap = cv2.VideoCapture(str(src))
        if not cap.isOpened():
            raise ValueError("Cannot open video file.")
        try:
            fps = float(cap.get(cv2.CAP_PROP_FPS) or 30.0)
            total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
            if total <= 0:
                raise ValueError("Video contains no readable frames.")
            clamped = max(0, min(total - 1, int(frame_idx)))
            cap.set(cv2.CAP_PROP_POS_FRAMES, clamped)
            ok, fr = cap.read()
            if not ok or fr is None:
                raise ValueError(f"Could not read frame {clamped}.")
            t_s = round(clamped / max(1e-3, fps), 3)
            return fr, t_s, round(fps, 3), total
        finally:
            cap.release()

    def upsert_taught_frame(
        self,
        db: Session,
        sample: TrainerSample,
        frame_idx: int,
        *,
        note: str,
        labels: list[str],
        boxes: list[dict[str, Any]],
        is_negative: bool = False,
        include_in_memory: bool = True,
        username: str = "admin",
        preloaded_frame: tuple[np.ndarray, float, float, int] | None = None,
    ) -> TrainerFrameAnnotation:
        _ensure_dirs()
        frame, t_s, fps, total = preloaded_frame if preloaded_frame is not None else self.extract_sample_frame(sample, frame_idx)
        clamped = max(0, min(total - 1, int(frame_idx))) if total > 0 else 0
        if sample.fps <= 0 and fps > 0:
            sample.fps = fps
        if sample.total_video_frames <= 0 and total > 0:
            sample.total_video_frames = total

        sample_frame_dir = FRAMES_DIR / f"sample_{sample.id}"
        sample_frame_dir.mkdir(parents=True, exist_ok=True)
        out_img = sample_frame_dir / f"f_{clamped:06d}.jpg"
        cv2.imwrite(str(out_img), frame, [int(cv2.IMWRITE_JPEG_QUALITY), 88])

        clean_labels = [str(l).strip().lower() for l in (labels or []) if str(l).strip()]
        neg = bool(is_negative or (clean_labels and all(l in NEGATIVE_LABELS for l in clean_labels)))
        if neg and not clean_labels:
            clean_labels = ["normal"]
        if not clean_labels:
            clean_labels = [sample.primary_label.strip().lower() or "normal"]
        primary = clean_labels[0]

        valid_boxes = [] if neg else [
            {
                "label": str(b.get("label") or primary).strip().lower(),
                "x1": round(max(0.0, min(1.0, float(b["x1"]))), 4),
                "y1": round(max(0.0, min(1.0, float(b["y1"]))), 4),
                "x2": round(max(0.0, min(1.0, float(b["x2"]))), 4),
                "y2": round(max(0.0, min(1.0, float(b["y2"]))), 4),
                "source": str(b.get("source") or "human"),
            }
            for b in (boxes or [])
            if float(b.get("x2", 0)) > float(b.get("x1", 0)) and float(b.get("y2", 0)) > float(b.get("y1", 0))
        ]
        fp = compute_frame_fingerprint(frame)
        feats = _extract_action_features(frame, self.pm)

        ann = (
            db.query(TrainerFrameAnnotation)
            .filter(TrainerFrameAnnotation.sample_id == sample.id, TrainerFrameAnnotation.frame_idx == clamped)
            .first()
        )
        now_dt = datetime.now(timezone.utc)
        if ann is None:
            ann = TrainerFrameAnnotation(
                sample_id=sample.id,
                file_sha256=sample.file_sha256,
                frame_idx=clamped,
                time_s=t_s,
                image_path=str(out_img),
                label=primary,
                labels_json=clean_labels,
                note=note.strip(),
                fingerprint_json=fp,
                is_negative=neg,
                suggested_boxes_json=[],
                approved_boxes_json=valid_boxes,
                features_json=feats,
                suggestion_source="human",
                approval_status="approved",
                approved=True,
                approved_by=username,
                approved_at=now_dt,
                include_in_memory=bool(include_in_memory),
            )
            db.add(ann)
        else:
            ann.file_sha256 = sample.file_sha256
            ann.time_s = t_s
            ann.image_path = str(out_img)
            ann.label = primary
            ann.labels_json = clean_labels
            ann.note = note.strip()
            ann.fingerprint_json = fp
            ann.is_negative = neg
            ann.approved_boxes_json = valid_boxes
            ann.features_json = feats
            ann.suggestion_source = "human"
            ann.approval_status = "approved"
            ann.approved = True
            ann.approved_by = username
            ann.approved_at = now_dt
            ann.include_in_memory = bool(include_in_memory)

        sample.status = "approved"
        db.commit()
        db.refresh(ann)
        return ann

    def delete_taught_frame(self, db: Session, sample_id: int, frame_idx: int) -> bool:
        ann = (
            db.query(TrainerFrameAnnotation)
            .filter(TrainerFrameAnnotation.sample_id == sample_id, TrainerFrameAnnotation.frame_idx == frame_idx)
            .first()
        )
        if not ann:
            return False
        try:
            Path(ann.image_path).unlink(missing_ok=True)
        except Exception:
            pass
        db.delete(ann)
        db.commit()
        return True

    def apply_to_range(
        self,
        db: Session,
        sample: TrainerSample,
        *,
        start_frame: int,
        end_frame: int,
        step: int = 1,
        note: str,
        labels: list[str],
        boxes: list[dict[str, Any]],
        is_negative: bool = False,
        include_in_memory: bool = True,
        username: str = "admin",
        max_saved: int = 300,
        skip_existing: bool = False,
    ) -> list[dict[str, Any]]:
        lo = max(0, min(int(start_frame), int(end_frame)))
        hi = max(int(start_frame), int(end_frame))
        stride = max(1, int(step))
        targets = list(range(lo, hi + 1, stride))[:max_saved]
        if skip_existing and targets:
            existing_set = {
                int(r[0])
                for r in db.query(TrainerFrameAnnotation.frame_idx)
                .filter(
                    TrainerFrameAnnotation.sample_id == sample.id,
                    TrainerFrameAnnotation.frame_idx.in_(targets),
                )
                .all()
            }
            targets = [t for t in targets if t not in existing_set]
        if not targets:
            return []

        # Open video ONCE when applying across many frames for fast filling
        cap = None
        fps = 1.0
        total = 1
        src = Path(sample.file_path)
        if sample.media_type == "video" and src.exists():
            cap = cv2.VideoCapture(str(src))
            if cap.isOpened():
                fps = float(cap.get(cv2.CAP_PROP_FPS) or 30.0)
                total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
            else:
                cap.release()
                cap = None

        saved: list[dict[str, Any]] = []
        try:
            for fi in targets:
                preloaded = None
                if cap is not None and total > 0:
                    clamped = max(0, min(total - 1, fi))
                    cap.set(cv2.CAP_PROP_POS_FRAMES, clamped)
                    ok, fr = cap.read()
                    if ok and fr is not None:
                        preloaded = (fr, round(clamped / max(1e-3, fps), 3), round(fps, 3), total)
                ann = self.upsert_taught_frame(
                    db,
                    sample,
                    fi,
                    note=note,
                    labels=labels,
                    boxes=boxes,
                    is_negative=is_negative,
                    include_in_memory=include_in_memory,
                    username=username,
                    preloaded_frame=preloaded,
                )
                saved.append(self.serialize_annotation(ann, include_image=False))
        finally:
            if cap is not None:
                cap.release()
        return saved

    def copy_previous_frame(
        self,
        db: Session,
        sample: TrainerSample,
        frame_idx: int,
        username: str = "admin",
    ) -> TrainerFrameAnnotation | None:
        prev = (
            db.query(TrainerFrameAnnotation)
            .filter(TrainerFrameAnnotation.sample_id == sample.id, TrainerFrameAnnotation.frame_idx < int(frame_idx))
            .order_by(TrainerFrameAnnotation.frame_idx.desc())
            .first()
        )
        if prev is None:
            return None
        return self.upsert_taught_frame(
            db,
            sample,
            frame_idx,
            note=prev.note or "",
            labels=list(prev.labels_json or [prev.label]),
            boxes=list(prev.approved_boxes_json or []),
            is_negative=prev.is_negative,
            include_in_memory=prev.include_in_memory,
            username=username,
        )

    def _create_opencv_tracker(self, tracker_type: str = "csrt") -> tuple[Any, str]:
        tt = (tracker_type or "csrt").strip().lower()
        if tt == "csrt" and hasattr(cv2, "TrackerCSRT_create") and hasattr(cv2, "TrackerCSRT_Params"):
            try:
                params = cv2.TrackerCSRT_Params()
                params.use_hog = True
                params.use_color_names = True
                params.use_gray = True
                params.use_segmentation = True
                params.use_channel_weights = True
                params.padding = 3.0
                params.psr_threshold = 0.045
                params.template_size = 240.0
                return cv2.TrackerCSRT_create(params), "csrt"
            except Exception:
                pass

        candidates = []
        if tt == "kcf":
            candidates = [("kcf", "TrackerKCF_create"), ("csrt", "TrackerCSRT_create"), ("mil", "TrackerMIL_create")]
        elif tt == "mil":
            candidates = [("mil", "TrackerMIL_create"), ("csrt", "TrackerCSRT_create")]
        else:
            candidates = [("csrt", "TrackerCSRT_create"), ("kcf", "TrackerKCF_create"), ("mil", "TrackerMIL_create")]
        legacy = getattr(cv2, "legacy", None)
        for name, fn_name in candidates:
            fn = getattr(cv2, fn_name, None) or (getattr(legacy, fn_name, None) if legacy else None)
            if callable(fn):
                return fn(), name
        raise RuntimeError("No OpenCV object tracker available in this environment.")

    def _crop_hsv_hist(self, frame: np.ndarray, x: int, y: int, w: int, h: int) -> np.ndarray | None:
        fh, fw = frame.shape[:2]
        x1, y1 = max(0, x), max(0, y)
        x2, y2 = min(fw, x + w), min(fh, y + h)
        if x2 - x1 < 4 or y2 - y1 < 4:
            return None
        crop = frame[y1:y2, x1:x2]
        hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
        hist = cv2.calcHist([hsv], [0, 1], None, [16, 16], [0, 180, 0, 256])
        cv2.normalize(hist, hist)
        return hist

    def _reacquire_template(
        self,
        frame: np.ndarray,
        template: np.ndarray,
        last_xywh: tuple[float, float, float, float],
        search_scale: float = 2.6,
        min_score: float = 0.50,
    ) -> tuple[float, float, float, float, float] | None:
        """Multi-scale normalized template matching near the last known position to recover after drift."""
        fh, fw = frame.shape[:2]
        lx, ly, lw, lh = last_xywh
        cx, cy = lx + lw * 0.5, ly + lh * 0.5
        sw = max(lw * search_scale, 120.0)
        sh = max(lh * search_scale, 120.0)
        sx1 = max(0, int(cx - sw * 0.5))
        sy1 = max(0, int(cy - sh * 0.5))
        sx2 = min(fw, int(cx + sw * 0.5))
        sy2 = min(fh, int(cy + sh * 0.5))
        roi = frame[sy1:sy2, sx1:sx2]
        if roi.size == 0:
            return None
        roi_g = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
        tpl_g = cv2.cvtColor(template, cv2.COLOR_BGR2GRAY)
        rh, rw = roi_g.shape[:2]

        best: tuple[float, float, float, float, float] | None = None
        for sc in (0.85, 1.0, 1.15):
            tw = max(8, int(round(tpl_g.shape[1] * sc)))
            th = max(8, int(round(tpl_g.shape[0] * sc)))
            if tw >= rw or th >= rh:
                continue
            resized = cv2.resize(tpl_g, (tw, th), interpolation=cv2.INTER_AREA if sc < 1.0 else cv2.INTER_LINEAR)
            res = cv2.matchTemplate(roi_g, resized, cv2.TM_CCOEFF_NORMED)
            _min_v, max_v, _min_l, max_l = cv2.minMaxLoc(res)
            if best is None or max_v > best[4]:
                best = (float(sx1 + max_l[0]), float(sy1 + max_l[1]), float(tw), float(th), float(max_v))
        if best is None or best[4] < min_score:
            return None
        return best

    def _box_iou_xywh(self, a: tuple[float, float, float, float], b: tuple[float, float, float, float]) -> float:
        ax1, ay1, aw, ah = a
        bx1, by1, bw, bh = b
        ax2, ay2 = ax1 + aw, ay1 + ah
        bx2, by2 = bx1 + bw, by1 + bh
        ix1, iy1 = max(ax1, bx1), max(ay1, by1)
        ix2, iy2 = min(ax2, bx2), min(ay2, by2)
        inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
        if inter <= 0.0:
            return 0.0
        return inter / max(1e-6, aw * ah + bw * bh - inter)

    def track_and_learn(
        self,
        db: Session,
        sample: TrainerSample,
        *,
        start_frame: int,
        end_frame: int,
        box: dict[str, Any],
        label: str,
        labels: list[str] | None = None,
        note: str = "",
        include_in_memory: bool = True,
        tracker_type: str = "csrt",
        step: int = 1,
        max_tracked: int = 150,
        refine_with_detector: bool = True,
        username: str = "admin",
    ) -> dict[str, Any]:
        """Hybrid accurate visual tracker:
        - Tuned CSRT (HOG + ColorNames + Segmentation) or KCF
        - HSV histogram + template appearance drift guard & multi-scale re-acquisition
        - Optional local YOLO/weapon detector snap to eliminate slow cumulative drift
        - Saves every tracked frame + moving box directly into SQLite for memory & training.
        """
        if sample.media_type != "video":
            raise ValueError("Object tracking requires a video sample.")
        src = Path(sample.file_path)
        if not src.exists():
            raise FileNotFoundError(f"Sample file not found: {src}")

        cap = cv2.VideoCapture(str(src))
        if not cap.isOpened():
            raise ValueError("Cannot open video file for tracking.")

        try:
            fps = float(cap.get(cv2.CAP_PROP_FPS) or 30.0)
            total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
            if total <= 0:
                raise ValueError("Video has no readable frames.")

            sf = max(0, min(total - 1, int(start_frame)))
            ef = max(sf, min(total - 1, int(end_frame)))
            ef = min(ef, sf + max(1, int(max_tracked)))
            stride = max(1, int(step))

            cap.set(cv2.CAP_PROP_POS_FRAMES, sf)
            ok, first_frame = cap.read()
            if not ok or first_frame is None:
                raise ValueError(f"Could not read start frame #{sf}.")

            fh, fw = first_frame.shape[:2]
            x1 = max(0, min(fw - 2, int(round(float(box["x1"]) * fw))))
            y1 = max(0, min(fh - 2, int(round(float(box["y1"]) * fh))))
            x2 = max(x1 + 2, min(fw, int(round(float(box["x2"]) * fw))))
            y2 = max(y1 + 2, min(fh, int(round(float(box["y2"]) * fh))))
            bw, bh = x2 - x1, y2 - y1
            if bw < 6 or bh < 6:
                raise ValueError("Tracker box is too small. Draw a larger box around the object.")

            tracker, used_name = self._create_opencv_tracker(tracker_type)
            tracker.init(first_frame, (x1, y1, bw, bh))
            seed_template = first_frame[y1:y2, x1:x2].copy()
            seed_hist = self._crop_hsv_hist(first_frame, x1, y1, bw, bh)
            last_xywh = (float(x1), float(y1), float(bw), float(bh))
            reacquired_count = 0
            snapped_count = 0

            clean_lbl = (label or sample.primary_label or "object").strip().lower()
            clean_labels = [str(l).strip().lower() for l in (labels or [clean_lbl]) if str(l).strip()]
            if clean_lbl not in clean_labels:
                clean_labels.insert(0, clean_lbl)

            seed_box = {
                "label": clean_lbl,
                "x1": round(x1 / fw, 4),
                "y1": round(y1 / fh, 4),
                "x2": round(x2 / fw, 4),
                "y2": round(y2 / fh, 4),
                "source": "human",
            }
            seed_ann = self.upsert_taught_frame(
                db,
                sample,
                sf,
                note=note,
                labels=clean_labels,
                boxes=[seed_box],
                is_negative=False,
                include_in_memory=include_in_memory,
                username=username,
                preloaded_frame=(first_frame, round(sf / max(1e-3, fps), 3), round(fps, 3), total),
            )
            saved_frames = [self.serialize_annotation(seed_ann, include_image=False)]
            last_frame = sf
            lost_at_frame: int | None = None

            for fi in range(sf + 1, ef + 1):
                ok_r, fr = cap.read()
                if not ok_r or fr is None:
                    lost_at_frame = fi
                    break

                ok_t, tb = tracker.update(fr)
                need_reacquire = not ok_t
                tx, ty, tw, th = (0.0, 0.0, 0.0, 0.0)
                if ok_t:
                    tx, ty, tw, th = [float(v) for v in tb]
                    if tw < 6.0 or th < 6.0 or (tx + tw) <= 1.0 or (ty + th) <= 1.0 or tx >= fw - 1 or ty >= fh - 1:
                        need_reacquire = True
                    elif seed_hist is not None:
                        cur_hist = self._crop_hsv_hist(fr, int(tx), int(ty), int(tw), int(th))
                        if cur_hist is not None:
                            corr = float(cv2.compareHist(seed_hist, cur_hist, cv2.HISTCMP_CORREL))
                            if corr < 0.25:
                                need_reacquire = True

                # Drift guard: try multi-scale template re-acquisition before giving up!
                if need_reacquire:
                    recovered = self._reacquire_template(fr, seed_template, last_xywh)
                    if recovered is not None:
                        tx, ty, tw, th, _sc = recovered
                        tracker, used_name = self._create_opencv_tracker(tracker_type)
                        rx1 = max(0, min(fw - 2, int(round(tx))))
                        ry1 = max(0, min(fh - 2, int(round(ty))))
                        rw = max(2, min(fw - rx1, int(round(tw))))
                        rh = max(2, min(fh - ry1, int(round(th))))
                        tracker.init(fr, (rx1, ry1, rw, rh))
                        tx, ty, tw, th = float(rx1), float(ry1), float(rw), float(rh)
                        reacquired_count += 1
                    else:
                        lost_at_frame = fi
                        break

                # Optional local detector snap to eliminate cumulative drift
                source_tag = f"tracker:{used_name}"
                if refine_with_detector and self.pm is not None and getattr(self.pm, "detector", None):
                    try:
                        dets = self.pm.detector.detect(fr)
                        raw_ws: list[dict[str, Any]] = []
                        if getattr(self.pm, "weapons", None):
                            self.pm.weapons.detect(fr, dets, [], camera_id=-(800000 + sample.id), raw_out=raw_ws)
                            self.pm.weapons.reset_camera(-(800000 + sample.id), reset_ids=True)
                        best_iou = 0.0
                        best_dxywh: tuple[float, float, float, float] | None = None
                        for cand_lbl, cb in (
                            [(d.class_name.lower(), d.bbox) for d in dets]
                            + [(str(w.get("canonical_class") or w.get("class_name") or "").lower(), w.get("bbox") or []) for w in raw_ws]
                        ):
                            if len(cb) != 4:
                                continue
                            # Match exact label or broad weapon family
                            if clean_lbl not in cand_lbl and cand_lbl not in clean_lbl:
                                continue
                            dx1, dy1, dx2, dy2 = [float(v) for v in cb]
                            dxywh = (dx1, dy1, max(1.0, dx2 - dx1), max(1.0, dy2 - dy1))
                            iou = self._box_iou_xywh((tx, ty, tw, th), dxywh)
                            if iou >= 0.30 and iou > best_iou:
                                best_iou = iou
                                best_dxywh = dxywh
                        if best_dxywh is not None:
                            tx = 0.65 * best_dxywh[0] + 0.35 * tx
                            ty = 0.65 * best_dxywh[1] + 0.35 * ty
                            tw = 0.65 * best_dxywh[2] + 0.35 * tw
                            th = 0.65 * best_dxywh[3] + 0.35 * th
                            source_tag = f"tracker:{used_name}+det"
                            snapped_count += 1
                    except Exception:
                        pass

                nx1 = max(0.0, min(1.0, tx / fw))
                ny1 = max(0.0, min(1.0, ty / fh))
                nx2 = max(0.0, min(1.0, (tx + tw) / fw))
                ny2 = max(0.0, min(1.0, (ty + th) / fh))
                if nx2 - nx1 < 0.01 or ny2 - ny1 < 0.01:
                    lost_at_frame = fi
                    break

                last_xywh = (tx, ty, tw, th)
                last_frame = fi
                if (fi - sf) % stride == 0 or fi == ef:
                    t_box = {
                        "label": clean_lbl,
                        "x1": round(nx1, 4),
                        "y1": round(ny1, 4),
                        "x2": round(nx2, 4),
                        "y2": round(ny2, 4),
                        "source": source_tag,
                    }
                    ann = self.upsert_taught_frame(
                        db,
                        sample,
                        fi,
                        note=note,
                        labels=clean_labels,
                        boxes=[t_box],
                        is_negative=False,
                        include_in_memory=include_in_memory,
                        username=username,
                        preloaded_frame=(fr, round(fi / max(1e-3, fps), 3), round(fps, 3), total),
                    )
                    saved_frames.append(self.serialize_annotation(ann, include_image=False))

            return {
                "tracker_used": used_name,
                "start_frame": sf,
                "last_frame": last_frame,
                "lost_at_frame": lost_at_frame,
                "tracked_count": len(saved_frames),
                "reacquired_count": reacquired_count,
                "snapped_count": snapped_count,
                "frames": saved_frames,
            }
        finally:
            cap.release()

    def interpolate_boxes(
        self,
        db: Session,
        sample: TrainerSample,
        *,
        start_frame: int,
        end_frame: int,
        start_box: dict[str, Any],
        end_box: dict[str, Any],
        label: str,
        labels: list[str] | None = None,
        note: str = "",
        include_in_memory: bool = True,
        username: str = "admin",
        max_frames: int = 200,
    ) -> dict[str, Any]:
        """Smoothly interpolate bounding box coordinates between two human keyframes (drift-free)."""
        if start_frame > end_frame:
            start_frame, end_frame = end_frame, start_frame
            start_box, end_box = end_box, start_box
        span = end_frame - start_frame
        if span <= 0:
            raise ValueError("Start and end frame must be different for interpolation.")
        if span > max_frames:
            end_frame = start_frame + max_frames
            span = max_frames

        cap = None
        fps = 1.0
        total = 1
        src = Path(sample.file_path)
        if sample.media_type == "video" and src.exists():
            cap = cv2.VideoCapture(str(src))
            if cap.isOpened():
                fps = float(cap.get(cv2.CAP_PROP_FPS) or 30.0)
                total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
            else:
                cap.release()
                cap = None

        clean_lbl = (label or sample.primary_label or "object").strip().lower()
        clean_labels = [str(l).strip().lower() for l in (labels or [clean_lbl]) if str(l).strip()]
        if clean_lbl not in clean_labels:
            clean_labels.insert(0, clean_lbl)

        saved: list[dict[str, Any]] = []
        try:
            for fi in range(start_frame, end_frame + 1):
                t = (fi - start_frame) / max(1, span)
                ibox = {
                    "label": clean_lbl,
                    "x1": round(float(start_box["x1"]) + t * (float(end_box["x1"]) - float(start_box["x1"])), 4),
                    "y1": round(float(start_box["y1"]) + t * (float(end_box["y1"]) - float(start_box["y1"])), 4),
                    "x2": round(float(start_box["x2"]) + t * (float(end_box["x2"]) - float(start_box["x2"])), 4),
                    "y2": round(float(start_box["y2"]) + t * (float(end_box["y2"]) - float(start_box["y2"])), 4),
                    "source": "human" if fi in (start_frame, end_frame) else "interpolated",
                }
                preloaded = None
                if cap is not None and total > 0:
                    clamped = max(0, min(total - 1, fi))
                    cap.set(cv2.CAP_PROP_POS_FRAMES, clamped)
                    ok, fr = cap.read()
                    if ok and fr is not None:
                        preloaded = (fr, round(clamped / max(1e-3, fps), 3), round(fps, 3), total)
                ann = self.upsert_taught_frame(
                    db,
                    sample,
                    fi,
                    note=note,
                    labels=clean_labels,
                    boxes=[ibox],
                    is_negative=False,
                    include_in_memory=include_in_memory,
                    username=username,
                    preloaded_frame=preloaded,
                )
                saved.append(self.serialize_annotation(ann, include_image=False))
        finally:
            if cap is not None:
                cap.release()
        return {
            "start_frame": start_frame,
            "end_frame": end_frame,
            "interpolated_count": len(saved),
            "frames": saved,
        }

    # ── Fill Between Frames (Atomic single DB commit + Undo + Conflict Guard) ──
    def _pair_boxes_for_fill(
        self,
        start_boxes: list[dict[str, Any]],
        end_boxes: list[dict[str, Any]],
    ) -> list[tuple[dict[str, Any], dict[str, Any]]]:
        """Pair boxes between start and end frames (same label first, then positional)."""
        if not start_boxes or not end_boxes:
            return []
        used_end: set[int] = set()
        pairs: list[tuple[dict[str, Any], dict[str, Any]]] = []
        # 1. Exact label matches in order
        for sb in start_boxes:
            s_lbl = str(sb.get("label") or "").strip().lower()
            match_idx = next(
                (i for i, eb in enumerate(end_boxes) if i not in used_end and str(eb.get("label") or "").strip().lower() == s_lbl),
                None,
            )
            if match_idx is not None:
                used_end.add(match_idx)
                pairs.append((sb, end_boxes[match_idx]))
        # 2. Fallback: match remaining boxes by index
        rem_start = [sb for sb in start_boxes if all(sb is not p[0] for p in pairs)]
        rem_end = [eb for i, eb in enumerate(end_boxes) if i not in used_end]
        for sb, eb in zip(rem_start, rem_end):
            pairs.append((sb, eb))
        return pairs

    def _snapshot_annotation(self, ann: TrainerFrameAnnotation) -> dict[str, Any]:
        return {
            "id": ann.id,
            "frame_idx": ann.frame_idx,
            "time_s": ann.time_s,
            "image_path": ann.image_path,
            "label": ann.label,
            "labels_json": list(ann.labels_json or []),
            "note": ann.note or "",
            "is_negative": bool(ann.is_negative),
            "approved_boxes_json": list(ann.approved_boxes_json or []),
            "suggested_boxes_json": list(ann.suggested_boxes_json or []),
            "features_json": dict(ann.features_json or {}),
            "fingerprint_json": dict(ann.fingerprint_json) if ann.fingerprint_json else None,
            "suggestion_source": ann.suggestion_source or "human",
            "approval_status": ann.approval_status or "approved",
            "approved": bool(ann.approved),
            "approved_by": ann.approved_by,
            "approved_at": ann.approved_at.isoformat() if ann.approved_at else None,
            "include_in_memory": bool(ann.include_in_memory),
        }

    def get_latest_fill_batch(self, db: Session, sample_id: int) -> dict[str, Any] | None:
        b = (
            db.query(TrainerFillBatch)
            .filter(TrainerFillBatch.sample_id == sample_id, TrainerFillBatch.undone.is_(False))
            .order_by(TrainerFillBatch.id.desc())
            .first()
        )
        if not b:
            return None
        return {
            "id": b.id,
            "sample_id": b.sample_id,
            "source_start_frame": b.source_start_frame,
            "source_end_frame": b.source_end_frame,
            "start_frame": b.start_frame,
            "end_frame": b.end_frame,
            "labels": list(b.labels_json or []),
            "filled_count": len(b.created_frame_ids_json or []) + len(b.previous_snapshots_json or []),
            "created_at": b.created_at.isoformat() if b.created_at else None,
        }

    def fill_between_frames(
        self,
        db: Session,
        sample: TrainerSample,
        *,
        start_frame: int,
        end_frame: int,
        overwrite_manual: bool = False,
        username: str = "admin",
    ) -> dict[str, Any]:
        """Atomically fill every frame strictly between start_frame and end_frame (step=1, none skipped).

        Rules:
        - Both endpoint frames must exist and share the exact same normalized label set.
        - Copies labels and description (note) to every frame in between.
        - If both endpoints have boxes, smoothly interpolates each paired box and marks source='auto'.
        - Never overwrites manually labelled frames unless overwrite_manual=True.
        - Warns if gap > 100 frames (over_limit_warning=True with exact gap_count).
        - Saves all frames + undo batch record in ONE single database commit.
        """
        sf = int(start_frame)
        ef = int(end_frame)
        if sf > ef:
            sf, ef = ef, sf
        if ef - sf <= 1:
            raise ValueError("No frames in between to fill (frames must be at least 2 apart).")

        a_start = (
            db.query(TrainerFrameAnnotation)
            .filter(TrainerFrameAnnotation.sample_id == sample.id, TrainerFrameAnnotation.frame_idx == sf)
            .first()
        )
        a_end = (
            db.query(TrainerFrameAnnotation)
            .filter(TrainerFrameAnnotation.sample_id == sample.id, TrainerFrameAnnotation.frame_idx == ef)
            .first()
        )
        if not a_start or not a_end:
            raise ValueError(f"Both frame #{sf} and frame #{ef} must be saved before filling between them.")

        labels_start = sorted({str(l).strip().lower() for l in (a_start.labels_json or [a_start.label]) if str(l).strip()})
        labels_end = sorted({str(l).strip().lower() for l in (a_end.labels_json or [a_end.label]) if str(l).strip()})
        if labels_start != labels_end:
            raise ValueError(
                f"Frames #{sf} ({', '.join(labels_start)}) and #{ef} ({', '.join(labels_end)}) have different labels — fill skipped."
            )

        inner_start = sf + 1
        inner_end = ef - 1
        targets = list(range(inner_start, inner_end + 1))
        gap_count = len(targets)
        over_limit_warning = gap_count > 100

        existing_rows = (
            db.query(TrainerFrameAnnotation)
            .filter(
                TrainerFrameAnnotation.sample_id == sample.id,
                TrainerFrameAnnotation.frame_idx.in_(targets),
            )
            .all()
        )
        existing_by_idx = {int(r.frame_idx): r for r in existing_rows}

        manual_conflicts = sorted(
            fi for fi, row in existing_by_idx.items()
            if (row.suggestion_source or "human") != "auto_fill"
        )
        if manual_conflicts and not overwrite_manual:
            return {
                "status": "needs_overwrite_confirm",
                "source_start_frame": sf,
                "source_end_frame": ef,
                "start_frame": inner_start,
                "end_frame": inner_end,
                "gap_count": gap_count,
                "over_limit_warning": over_limit_warning,
                "labels": labels_start,
                "conflict_frames": manual_conflicts,
                "conflict_details": [
                    {
                        "frame_idx": fi,
                        "labels": list(existing_by_idx[fi].labels_json or [existing_by_idx[fi].label]),
                        "note": existing_by_idx[fi].note or "",
                    }
                    for fi in manual_conflicts
                ],
            }

        # Prepare boxes (smoothly interpolate ONLY when both endpoints have boxes)
        start_boxes = list(a_start.approved_boxes_json or [])
        end_boxes = list(a_end.approved_boxes_json or [])
        box_pairs = self._pair_boxes_for_fill(start_boxes, end_boxes)
        copied_note = (a_start.note or "").strip() or (a_end.note or "").strip()
        is_neg = bool(a_start.is_negative and a_end.is_negative)
        include_mem = bool(a_start.include_in_memory or a_end.include_in_memory)
        primary_lbl = labels_start[0] if labels_start else "normal"
        now_dt = datetime.now(timezone.utc)

        # Open video ONCE to capture real JPEGs + timestamps + fingerprints
        _ensure_dirs()
        sample_frame_dir = FRAMES_DIR / f"sample_{sample.id}"
        sample_frame_dir.mkdir(parents=True, exist_ok=True)
        cap = None
        fps = float(sample.fps or 30.0)
        src = Path(sample.file_path)
        if sample.media_type == "video" and src.exists():
            cap = cv2.VideoCapture(str(src))
            if cap.isOpened():
                fps = float(cap.get(cv2.CAP_PROP_FPS) or fps or 30.0)
            else:
                cap.release()
                cap = None

        created_rows: list[TrainerFrameAnnotation] = []
        previous_snapshots: list[dict[str, Any]] = []
        try:
            if cap is not None:
                cap.set(cv2.CAP_PROP_POS_FRAMES, inner_start)
            for fi in targets:
                t_s = round(fi / max(1e-3, fps), 3)
                out_img = sample_frame_dir / f"f_{fi:06d}.jpg"
                fp = None
                if cap is not None:
                    ok, fr = cap.read()
                    if ok and fr is not None:
                        cv2.imwrite(str(out_img), fr, [int(cv2.IMWRITE_JPEG_QUALITY), 85])
                        fp = compute_frame_fingerprint(fr)

                # Smooth linear interpolation for every paired box, marked source="auto"
                frac = (fi - sf) / max(1, ef - sf)
                interp_boxes: list[dict[str, Any]] = []
                if not is_neg and box_pairs:
                    for sb, eb in box_pairs:
                        interp_boxes.append({
                            "label": str(sb.get("label") or primary_lbl).strip().lower(),
                            "x1": round(float(sb["x1"]) + frac * (float(eb["x1"]) - float(sb["x1"])), 4),
                            "y1": round(float(sb["y1"]) + frac * (float(eb["y1"]) - float(sb["y1"])), 4),
                            "x2": round(float(sb["x2"]) + frac * (float(eb["x2"]) - float(sb["x2"])), 4),
                            "y2": round(float(sb["y2"]) + frac * (float(eb["y2"]) - float(sb["y2"])), 4),
                            "source": "auto",
                        })

                existing = existing_by_idx.get(fi)
                if existing is not None:
                    previous_snapshots.append(self._snapshot_annotation(existing))
                    existing.file_sha256 = sample.file_sha256
                    existing.time_s = t_s
                    if out_img.exists():
                        existing.image_path = str(out_img)
                    existing.label = primary_lbl
                    existing.labels_json = labels_start
                    existing.note = copied_note
                    if fp is not None:
                        existing.fingerprint_json = fp
                    existing.is_negative = is_neg
                    existing.approved_boxes_json = interp_boxes
                    existing.suggestion_source = "auto_fill"
                    existing.approval_status = "approved"
                    existing.approved = True
                    existing.approved_by = username
                    existing.approved_at = now_dt
                    existing.include_in_memory = include_mem
                else:
                    new_ann = TrainerFrameAnnotation(
                        sample_id=sample.id,
                        file_sha256=sample.file_sha256,
                        frame_idx=fi,
                        time_s=t_s,
                        image_path=str(out_img),
                        label=primary_lbl,
                        labels_json=labels_start,
                        note=copied_note,
                        fingerprint_json=fp,
                        is_negative=is_neg,
                        suggested_boxes_json=[],
                        approved_boxes_json=interp_boxes,
                        features_json={},
                        suggestion_source="auto_fill",
                        approval_status="approved",
                        approved=True,
                        approved_by=username,
                        approved_at=now_dt,
                        include_in_memory=include_mem,
                    )
                    db.add(new_ann)
                    created_rows.append(new_ann)
        finally:
            if cap is not None:
                cap.release()

        # Assign auto-increment IDs within the SAME transaction before committing once
        db.flush()
        batch = TrainerFillBatch(
            sample_id=sample.id,
            source_start_frame=sf,
            source_end_frame=ef,
            start_frame=inner_start,
            end_frame=inner_end,
            labels_json=labels_start,
            created_frame_ids_json=[int(r.id) for r in created_rows],
            previous_snapshots_json=previous_snapshots,
            undone=False,
            created_by=username,
        )
        db.add(batch)
        # ONE SINGLE atomic database commit for the entire fill + undo record
        db.commit()
        db.refresh(batch)

        return {
            "status": "applied",
            "batch_id": batch.id,
            "source_start_frame": sf,
            "source_end_frame": ef,
            "start_frame": inner_start,
            "end_frame": inner_end,
            "gap_count": gap_count,
            "filled_count": gap_count,
            "created_count": len(created_rows),
            "overwritten_count": len(previous_snapshots),
            "interpolated_boxes": len(box_pairs) if not is_neg else 0,
            "labels": labels_start,
            "over_limit_warning": over_limit_warning,
        }

    def undo_last_fill(self, db: Session, sample_id: int) -> dict[str, Any]:
        """Atomically undo the latest fill-between-frames operation for a sample."""
        batch = (
            db.query(TrainerFillBatch)
            .filter(TrainerFillBatch.sample_id == sample_id, TrainerFillBatch.undone.is_(False))
            .order_by(TrainerFillBatch.id.desc())
            .first()
        )
        if not batch:
            raise ValueError("No fill-between-frames action available to undo.")

        removed_count = 0
        created_ids = list(batch.created_frame_ids_json or [])
        if created_ids:
            to_del = (
                db.query(TrainerFrameAnnotation)
                .filter(TrainerFrameAnnotation.id.in_(created_ids))
                .all()
            )
            for row in to_del:
                db.delete(row)
                removed_count += 1

        restored_count = 0
        for snap in (batch.previous_snapshots_json or []):
            row = (
                db.query(TrainerFrameAnnotation)
                .filter(TrainerFrameAnnotation.id == int(snap["id"]))
                .first()
            )
            if row:
                row.time_s = snap["time_s"]
                row.image_path = snap["image_path"]
                row.label = snap["label"]
                row.labels_json = snap["labels_json"]
                row.note = snap["note"]
                row.is_negative = bool(snap["is_negative"])
                row.approved_boxes_json = snap["approved_boxes_json"]
                row.suggested_boxes_json = snap["suggested_boxes_json"]
                row.features_json = snap["features_json"]
                row.fingerprint_json = snap["fingerprint_json"]
                row.suggestion_source = snap["suggestion_source"]
                row.approval_status = snap["approval_status"]
                row.approved = bool(snap["approved"])
                row.approved_by = snap["approved_by"]
                row.approved_at = datetime.fromisoformat(snap["approved_at"]) if snap.get("approved_at") else None
                row.include_in_memory = bool(snap["include_in_memory"])
                restored_count += 1

        batch.undone = True
        # Single atomic commit for undo
        db.commit()
        return {
            "status": "undone",
            "batch_id": batch.id,
            "start_frame": batch.start_frame,
            "end_frame": batch.end_frame,
            "removed_count": removed_count,
            "restored_count": restored_count,
        }

    # ── 3-Tier Test Engine (Exact Hash | Frame Similarity | AI Estimate) ──
    def test_media_against_trainer(
        self,
        db: Session,
        file_path: Path,
        filename: str,
        *,
        use_gemini: bool = True,
        similarity_threshold: float = 0.80,
        max_sample_frames: int = 16,
    ) -> dict[str, Any]:
        """Test an uploaded video/image against taught notes with strict honesty labelling:

        1. exact_hash_match -> 'From your saved notes' (is_fresh_detection=False)
        2. similarity_match -> 'From your saved notes (matched by frame similarity)' (is_fresh_detection=False)
        3. ai_estimate      -> 'AI estimate' using top similar saved frames as Gemini refs + local detector
                               (is_fresh_detection=True; says 'not sure' when unsure or Gemini unavailable)
        """
        if not file_path.exists() or file_path.stat().st_size == 0:
            raise ValueError("Uploaded test file is missing or empty.")

        test_sha = compute_sha256(file_path)
        ext = file_path.suffix.lower()
        is_image = ext in {".jpg", ".jpeg", ".png", ".webp", ".bmp"}

        # ── TIER 1: EXACT FILE HASH MATCH ──
        exact_rows = (
            db.query(TrainerFrameAnnotation)
            .filter(TrainerFrameAnnotation.file_sha256 == test_sha, TrainerFrameAnnotation.approved.is_(True))
            .order_by(TrainerFrameAnnotation.frame_idx.asc())
            .all()
        )
        if exact_rows:
            sample = exact_rows[0].sample
            return {
                "mode": "exact_hash_match",
                "source_label": "From your saved notes",
                "is_fresh_detection": False,
                "filename": filename,
                "file_sha256": test_sha,
                "matched_sample_id": sample.id if sample else None,
                "matched_sample_name": sample.filename if sample else None,
                "overall_details": sample.description if sample else "",
                "primary_label": sample.primary_label if sample else exact_rows[0].label,
                "match_score": 1.0,
                "entries": [
                    {
                        "frame_idx": r.frame_idx,
                        "time_s": r.time_s,
                        "labels": list(r.labels_json or [r.label]),
                        "note": r.note or "",
                        "boxes": list(r.approved_boxes_json or []),
                        "is_negative": r.is_negative,
                        "match_score": 1.0,
                        "image_data_url": _encode_file_data_url(Path(r.image_path), max_dim=320),
                    }
                    for r in exact_rows
                ],
                "references_used": [],
                "gemini_status": "skipped (exact saved notes)",
            }

        # Sample frames from the test video/image
        sampled: list[tuple[int, float, np.ndarray]] = []
        if is_image:
            img = cv2.imread(str(file_path))
            if img is None:
                raise ValueError("Cannot decode test image.")
            sampled.append((0, 0.0, img))
        else:
            cap = cv2.VideoCapture(str(file_path))
            if not cap.isOpened():
                raise ValueError("Cannot open test video.")
            try:
                fps = float(cap.get(cv2.CAP_PROP_FPS) or 30.0)
                total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
                if total <= 0:
                    raise ValueError("Test video contains no readable frames.")
                idxs = sorted({int(i) for i in np.linspace(0, total - 1, num=min(max_sample_frames, total), dtype=int)})
                for fi in idxs:
                    cap.set(cv2.CAP_PROP_POS_FRAMES, fi)
                    ok, fr = cap.read()
                    if ok and fr is not None:
                        sampled.append((fi, round(fi / max(1e-3, fps), 2), fr))
            finally:
                cap.release()

        if not sampled:
            raise ValueError("No readable frames extracted from test file.")

        # Load taught frames with fingerprints from SQLite
        taught = (
            db.query(TrainerFrameAnnotation)
            .filter(TrainerFrameAnnotation.approved.is_(True))
            .all()
        )
        taught_with_fp: list[tuple[TrainerFrameAnnotation, dict[str, Any]]] = []
        for a in taught:
            fp = a.fingerprint_json
            if not fp and Path(a.image_path).exists():
                im = cv2.imread(str(a.image_path))
                if im is not None:
                    fp = compute_frame_fingerprint(im)
                    a.fingerprint_json = fp
            if fp:
                taught_with_fp.append((a, fp))
        if taught_with_fp:
            try:
                db.commit()
            except Exception:
                db.rollback()

        # Score every sampled test frame against saved taught frames
        per_frame_matches: list[dict[str, Any]] = []
        best_overall_by_ann: dict[int, tuple[float, TrainerFrameAnnotation, int, float]] = {}
        for t_fi, t_s, t_frame in sampled:
            t_fp = compute_frame_fingerprint(t_frame)
            best_sim = 0.0
            best_ann: TrainerFrameAnnotation | None = None
            for ann, a_fp in taught_with_fp:
                sim = frame_similarity(t_fp, a_fp)
                if sim > best_sim:
                    best_sim = sim
                    best_ann = ann
                prev = best_overall_by_ann.get(ann.id)
                if prev is None or sim > prev[0]:
                    best_overall_by_ann[ann.id] = (sim, ann, t_fi, t_s)
            if best_ann is not None:
                per_frame_matches.append({
                    "test_frame_idx": t_fi,
                    "test_time_s": t_s,
                    "saved_sample_id": best_ann.sample_id,
                    "saved_frame_idx": best_ann.frame_idx,
                    "saved_time_s": best_ann.time_s,
                    "labels": list(best_ann.labels_json or [best_ann.label]),
                    "note": best_ann.note or "",
                    "boxes": list(best_ann.approved_boxes_json or []),
                    "is_negative": best_ann.is_negative,
                    "match_score": best_sim,
                    "image_data_url": _encode_cv_data_url(t_frame, max_dim=320, quality=72),
                })

        # ── TIER 2: SIMILARITY MATCH (RE-ENCODED OR TRIMMED COPY) ──
        strong = [m for m in per_frame_matches if m["match_score"] >= similarity_threshold]
        # Require either >= 2 strong frame matches or a single very strong match (>= 0.88) for image/short clip
        is_copy_match = (len(strong) >= 2 and (len(strong) / max(1, len(per_frame_matches))) >= 0.30) or (
            len(per_frame_matches) == 1 and len(strong) == 1 and strong[0]["match_score"] >= 0.88
        )
        if is_copy_match:
            avg_score = round(sum(m["match_score"] for m in strong) / len(strong), 4)
            # Pick dominant saved sample
            dom_sid = Counter(m["saved_sample_id"] for m in strong).most_common(1)[0][0]
            dom_sample = db.query(TrainerSample).filter(TrainerSample.id == dom_sid).first()
            return {
                "mode": "similarity_match",
                "source_label": "From your saved notes (matched by frame similarity)",
                "is_fresh_detection": False,
                "filename": filename,
                "file_sha256": test_sha,
                "matched_sample_id": dom_sid,
                "matched_sample_name": dom_sample.filename if dom_sample else None,
                "overall_details": dom_sample.description if dom_sample else "",
                "primary_label": dom_sample.primary_label if dom_sample else (strong[0]["labels"][0] if strong[0]["labels"] else "unknown"),
                "match_score": avg_score,
                "matched_frames_count": len(strong),
                "total_sampled_frames": len(per_frame_matches),
                "entries": strong,
                "references_used": [],
                "gemini_status": "skipped (matched saved copy)",
            }

        # ── TIER 3: NEW VIDEO -> AI ESTIMATE (MOST SIMILAR REFS + LOCAL + GEMINI) ──
        ranked_refs = sorted(best_overall_by_ann.values(), key=lambda x: x[0], reverse=True)[:3]
        references_used: list[dict[str, Any]] = []
        ref_parts: list[Any] = []
        from google.genai import types

        for sim, ann, _tfi, _ts in ranked_refs:
            lbls = list(ann.labels_json or [ann.label])
            references_used.append({
                "annotation_id": ann.id,
                "sample_id": ann.sample_id,
                "sample_name": ann.sample.filename if ann.sample else f"sample #{ann.sample_id}",
                "saved_frame_idx": ann.frame_idx,
                "saved_time_s": ann.time_s,
                "labels": lbls,
                "note": ann.note or "",
                "match_score": sim,
                "image_data_url": _encode_file_data_url(Path(ann.image_path), max_dim=280),
            })
            if Path(ann.image_path).exists():
                rim = cv2.imread(str(ann.image_path))
                if rim is not None:
                    rim = _blur_faces(rim)
                    ok, buf = cv2.imencode(".jpg", cv2.resize(rim, (min(512, rim.shape[1]), int(rim.shape[0] * min(1.0, 512 / max(1, rim.shape[1]))))), [int(cv2.IMWRITE_JPEG_QUALITY), 75])
                    if ok:
                        ref_parts.append(f"[Reference saved frame: labels={lbls}, note='{(ann.note or '')[:160]}', sim={sim:.2f}]")
                        ref_parts.append(types.Part.from_bytes(data=buf.tobytes(), mime_type="image/jpeg"))

        # Run local detector on sampled frames
        local_hits: Counter[str] = Counter()
        local_max_conf: dict[str, float] = {}
        if self.pm and getattr(self.pm, "detector", None):
            for fi, _ts, fr in sampled[:6]:
                try:
                    dets = self.pm.detector.detect(fr)
                    for d in dets:
                        cn = d.class_name.lower()
                        local_hits[cn] += 1
                        local_max_conf[cn] = max(local_max_conf.get(cn, 0.0), float(d.confidence))
                    if getattr(self.pm, "weapons", None):
                        raw_ws: list[dict[str, Any]] = []
                        self.pm.weapons.detect(fr, dets, [], camera_id=-(900000 + fi), raw_out=raw_ws)
                        self.pm.weapons.reset_camera(-(900000 + fi), reset_ids=True)
                        for w in raw_ws:
                            cn = str(w.get("canonical_class") or w.get("class_name") or "").lower()
                            if cn:
                                local_hits[cn] += 1
                                local_max_conf[cn] = max(local_max_conf.get(cn, 0.0), float(w.get("confidence", 0.0)))
                except Exception:
                    pass

        local_summary = [
            {"label": k, "hits": v, "max_confidence": round(local_max_conf.get(k, 0.0), 3)}
            for k, v in local_hits.most_common(6)
        ]

        # Optional Gemini call via single centralized gateway (<= 2 requests max)
        gemini_status = "skipped"
        ai_verdict = "not sure"
        ai_confidence = 0.0
        ai_labels: list[str] = []
        ai_reason = "No clear evidence yet."
        unsure = True

        if use_gemini:
            gw = getattr(getattr(self.pm, "gemini_verifier", None), "gateway", None)
            if gw is None:
                from app.services.gemini_gateway import gemini_gateway as gw
            test_parts: list[Any] = []
            for fi, ts, fr in sampled[:4]:
                proc = _blur_faces(fr)
                ok, buf = cv2.imencode(".jpg", proc, [int(cv2.IMWRITE_JPEG_QUALITY), 78])
                if ok:
                    test_parts.append(f"[Test video frame #{fi} t={ts:.2f}s]")
                    test_parts.append(types.Part.from_bytes(data=buf.tobytes(), mime_type="image/jpeg"))
            prompt = (
                "You are analyzing a NEW unseen test video/image using the user's most similar saved reference frames.\n"
                f"Local detector summary: {json.dumps(local_summary)}\n"
                "Rules:\n"
                "- Do NOT assume the test video is the same event as the references — compare carefully.\n"
                "- If unsure, blurry, occluded, or ambiguous, set unsure=true and verdict='not sure'.\n"
                "- Do NOT identify individuals or infer demographics.\n"
                "- Return strictly valid JSON matching the schema."
            )
            gw_res = gw.generate_json(
                purpose="trainer_test_estimate",
                contents=[prompt] + ref_parts + test_parts,
                response_schema=TrainerTestEstimateSchema,
                max_requests=2,
                allow_retry=True,
            )
            if gw_res.ok:
                parsed = TrainerTestEstimateSchema.model_validate_json(gw_res.text)
                gemini_status = "completed"
                ai_confidence = round(float(parsed.confidence), 3)
                unsure = bool(parsed.unsure or ai_confidence < 0.50 or "not sure" in parsed.verdict.lower())
                ai_verdict = "not sure" if unsure else parsed.verdict
                ai_labels = parsed.labels
                ai_reason = parsed.reason
            else:
                gemini_status = f"unavailable ({gw_res.reason})"
                unsure = True
                ai_verdict = "not sure"
                ai_reason = f"Local models only — {gw_res.reason}"
        else:
            gemini_status = "disabled"
            unsure = True
            ai_verdict = "not sure"
            ai_reason = "Local models only (Gemini disabled)."

        return {
            "mode": "ai_estimate",
            "source_label": "AI estimate",
            "is_fresh_detection": True,
            "filename": filename,
            "file_sha256": test_sha,
            "match_score": ranked_refs[0][0] if ranked_refs else 0.0,
            "verdict": ai_verdict,
            "unsure": unsure,
            "confidence": ai_confidence,
            "labels": ai_labels,
            "reason": ai_reason,
            "local_summary": local_summary,
            "references_used": references_used,
            "entries": [],
            "gemini_status": gemini_status,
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
