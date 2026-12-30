from __future__ import annotations

import json
import shutil
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import cv2
from fastapi import APIRouter, Depends, File, Form, HTTPException, Query, UploadFile, status
from pydantic import BaseModel, Field
from sqlalchemy.orm import Session

from app.api.deps import get_current_user, require_roles
from app.db.database import get_db
from app.db.models import TrainerFrameAnnotation, TrainerModelVersion, TrainerSample, User
from app.services.audit import log_audit
from app.services.pipeline import pipeline_manager
from app.services.trainer import (
    NEGATIVE_LABELS,
    TRAINER_DIR,
    UPLOADS_DIR,
    _encode_cv_data_url,
    _encode_file_data_url,
    _ensure_dirs,
    compute_sha256,
)

router = APIRouter(prefix="/api/trainer", tags=["trainer"])

VIDEO_EXTS = {".mp4", ".avi", ".mov", ".mkv", ".webm"}
IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}


def _serialize_sample(s: TrainerSample) -> dict[str, Any]:
    anns = s.annotations or []
    return {
        "id": s.id,
        "filename": s.filename,
        "media_type": s.media_type,
        "task_type": s.task_type,
        "primary_label": s.primary_label,
        "description": s.description,
        "time_ranges": s.time_ranges_json or [],
        "duration_s": s.duration_s,
        "fps": s.fps,
        "total_video_frames": s.total_video_frames,
        "file_sha256": s.file_sha256,
        "width": s.width,
        "height": s.height,
        "is_negative": s.is_negative,
        "status": s.status,
        "created_by": s.created_by,
        "created_at": s.created_at.isoformat() if s.created_at else None,
        "total_frames": len(anns),
        "approved_frames": sum(1 for a in anns if a.approved),
        "pending_frames": sum(1 for a in anns if not a.approved and a.approval_status == "pending_review"),
    }


def _serialize_model(m: TrainerModelVersion) -> dict[str, Any]:
    return {
        "id": m.id,
        "task_type": m.task_type,
        "version_tag": m.version_tag,
        "file_path": m.file_path,
        "base_model": m.base_model,
        "dataset_version": m.dataset_version,
        "status": m.status,
        "metrics": m.metrics_json or {},
        "comparison": m.comparison_json,
        "classes": m.classes_json or [],
        "split_summary": m.split_summary_json or {},
        "created_at": m.created_at.isoformat() if m.created_at else None,
        "activated_at": m.activated_at.isoformat() if m.activated_at else None,
    }


@router.get("/stats")
def get_trainer_stats(_: User = Depends(get_current_user), db: Session = Depends(get_db)):
    stats = pipeline_manager.trainer.get_stats(db)
    quota = pipeline_manager.gemini_verifier.quota_snapshot()
    return {**stats, "gemini_quota": quota}


@router.get("/samples")
def list_samples(_: User = Depends(get_current_user), db: Session = Depends(get_db)):
    rows = db.query(TrainerSample).order_by(TrainerSample.created_at.desc()).all()
    return [_serialize_sample(r) for r in rows]


@router.post("/samples", status_code=status.HTTP_201_CREATED)
def upload_sample(
    file: UploadFile = File(...),
    task_type: str = Form(default="weapon"),
    primary_label: str = Form(default="normal"),
    description: str = Form(default=""),
    time_ranges_json: str = Form(default="[]"),
    is_negative: bool = Form(default=False),
    user: User = Depends(require_roles("admin", "operator")),
    db: Session = Depends(get_db),
):
    ext = Path(file.filename or "").suffix.lower()
    if ext in VIDEO_EXTS:
        media_type = "video"
    elif ext in IMAGE_EXTS:
        media_type = "image"
    else:
        raise HTTPException(status_code=400, detail=f"Unsupported file extension: {ext}")

    if task_type not in {"weapon", "action", "negative"}:
        raise HTTPException(status_code=400, detail="task_type must be weapon, action, or negative")

    try:
        parsed_ranges = json.loads(time_ranges_json or "[]")
        if not isinstance(parsed_ranges, list):
            parsed_ranges = []
    except Exception:
        parsed_ranges = []

    _ensure_dirs()
    dest = UPLOADS_DIR / f"{uuid.uuid4().hex}{ext}"
    with dest.open("wb") as out:
        shutil.copyfileobj(file.file, out)

    width, height, duration_s, fps_val, total_frames = 0, 0, 0.0, 1.0, 1
    if media_type == "image":
        img = cv2.imread(str(dest))
        if img is None:
            dest.unlink(missing_ok=True)
            raise HTTPException(status_code=400, detail="Could not decode uploaded image.")
        height, width = img.shape[:2]
    else:
        cap = cv2.VideoCapture(str(dest))
        if not cap.isOpened():
            dest.unlink(missing_ok=True)
            raise HTTPException(status_code=400, detail="Could not open uploaded video.")
        fps_val = float(cap.get(cv2.CAP_PROP_FPS) or 30.0)
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)
        duration_s = round(total_frames / max(1e-3, fps_val), 2)
        cap.release()

    lbl = primary_label.strip().lower() or "normal"
    neg_flag = bool(is_negative or task_type == "negative" or lbl in NEGATIVE_LABELS)
    sample = TrainerSample(
        filename=file.filename or dest.name,
        file_path=str(dest),
        file_sha256=compute_sha256(dest),
        media_type=media_type,
        task_type=task_type,
        primary_label=lbl,
        description=description.strip(),
        time_ranges_json=parsed_ranges,
        duration_s=duration_s,
        fps=round(fps_val, 3),
        total_video_frames=total_frames,
        width=width,
        height=height,
        is_negative=neg_flag,
        status="uploaded",
        created_by=user.username,
    )
    db.add(sample)
    db.commit()
    db.refresh(sample)
    log_audit(db, "trainer_sample_uploaded", user=user, resource_type="trainer_sample", resource_id=sample.id, details={"label": lbl, "media_type": media_type})
    return _serialize_sample(sample)


@router.delete("/samples/{sample_id}", status_code=status.HTTP_204_NO_CONTENT)
def delete_sample(sample_id: int, user: User = Depends(require_roles("admin", "operator")), db: Session = Depends(get_db)):
    s = db.query(TrainerSample).filter(TrainerSample.id == sample_id).first()
    if not s:
        raise HTTPException(status_code=404, detail="Sample not found")
    try:
        Path(s.file_path).unlink(missing_ok=True)
    except Exception:
        pass
    db.delete(s)
    db.commit()
    log_audit(db, "trainer_sample_deleted", user=user, resource_type="trainer_sample", resource_id=sample_id)


@router.post("/samples/{sample_id}/suggest")
def suggest_sample_frames(
    sample_id: int,
    max_frames: int = Query(default=6, ge=1, le=20),
    use_gemini: bool = Query(default=True),
    _: User = Depends(require_roles("admin", "operator")),
    db: Session = Depends(get_db),
):
    s = db.query(TrainerSample).filter(TrainerSample.id == sample_id).first()
    if not s:
        raise HTTPException(status_code=404, detail="Sample not found")
    try:
        frames = pipeline_manager.trainer.suggest_frames_for_sample(db, s, max_frames=max_frames, use_gemini=use_gemini)
        return {"sample_id": sample_id, "frames": frames}
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc))


@router.get("/samples/{sample_id}/frames")
def list_sample_frames(
    sample_id: int,
    include_images: bool = Query(default=True),
    _: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    s = db.query(TrainerSample).filter(TrainerSample.id == sample_id).first()
    if not s:
        raise HTTPException(status_code=404, detail="Sample not found")
    anns = (
        db.query(TrainerFrameAnnotation)
        .filter(TrainerFrameAnnotation.sample_id == sample_id)
        .order_by(TrainerFrameAnnotation.frame_idx.asc())
        .all()
    )
    return [pipeline_manager.trainer.serialize_annotation(a, include_image=include_images) for a in anns]


@router.get("/samples/{sample_id}/video-frame")
def get_sample_video_frame(
    sample_id: int,
    frame_idx: int = Query(default=0, ge=0),
    _: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    s = db.query(TrainerSample).filter(TrainerSample.id == sample_id).first()
    if not s:
        raise HTTPException(status_code=404, detail="Sample not found")
    try:
        frame, t_s, fps, total = pipeline_manager.trainer.extract_sample_frame(s, frame_idx)
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc))

    clamped = max(0, min(total - 1, frame_idx)) if total > 0 else 0
    ann = (
        db.query(TrainerFrameAnnotation)
        .filter(TrainerFrameAnnotation.sample_id == sample_id, TrainerFrameAnnotation.frame_idx == clamped)
        .first()
    )
    return {
        "sample_id": sample_id,
        "file_sha256": s.file_sha256,
        "frame_idx": clamped,
        "time_s": t_s,
        "fps": fps,
        "total_frames": total,
        "image_data_url": _encode_cv_data_url(frame, max_dim=880, quality=84),
        "saved": pipeline_manager.trainer.serialize_annotation(ann, include_image=False) if ann else None,
    }


class TeachFrameRequest(BaseModel):
    note: str = ""
    labels: list[str] = Field(default_factory=list)
    boxes: list[dict[str, Any]] = Field(default_factory=list)
    is_negative: bool = False
    include_in_memory: bool = True


@router.put("/samples/{sample_id}/frames/{frame_idx}")
def save_taught_frame(
    sample_id: int,
    frame_idx: int,
    payload: TeachFrameRequest,
    user: User = Depends(require_roles("admin", "operator")),
    db: Session = Depends(get_db),
):
    s = db.query(TrainerSample).filter(TrainerSample.id == sample_id).first()
    if not s:
        raise HTTPException(status_code=404, detail="Sample not found")
    try:
        ann = pipeline_manager.trainer.upsert_taught_frame(
            db,
            s,
            frame_idx,
            note=payload.note,
            labels=payload.labels,
            boxes=payload.boxes,
            is_negative=payload.is_negative,
            include_in_memory=payload.include_in_memory,
            username=user.username,
        )
        return pipeline_manager.trainer.serialize_annotation(ann, include_image=False)
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc))


@router.delete("/samples/{sample_id}/frames/{frame_idx}", status_code=status.HTTP_204_NO_CONTENT)
def delete_taught_frame(
    sample_id: int,
    frame_idx: int,
    _: User = Depends(require_roles("admin", "operator")),
    db: Session = Depends(get_db),
):
    ok = pipeline_manager.trainer.delete_taught_frame(db, sample_id, frame_idx)
    if not ok:
        raise HTTPException(status_code=404, detail="Taught frame not found")


class ApplyRangeRequest(BaseModel):
    start_frame: int = Field(ge=0)
    end_frame: int = Field(ge=0)
    step: int = Field(default=1, ge=1, le=120)
    note: str = ""
    labels: list[str] = Field(default_factory=list)
    boxes: list[dict[str, Any]] = Field(default_factory=list)
    is_negative: bool = False
    include_in_memory: bool = True
    skip_existing: bool = False


@router.post("/samples/{sample_id}/frames/apply-range")
def apply_taught_range(
    sample_id: int,
    payload: ApplyRangeRequest,
    user: User = Depends(require_roles("admin", "operator")),
    db: Session = Depends(get_db),
):
    s = db.query(TrainerSample).filter(TrainerSample.id == sample_id).first()
    if not s:
        raise HTTPException(status_code=404, detail="Sample not found")
    try:
        saved = pipeline_manager.trainer.apply_to_range(
            db,
            s,
            start_frame=payload.start_frame,
            end_frame=payload.end_frame,
            step=payload.step,
            note=payload.note,
            labels=payload.labels,
            boxes=payload.boxes,
            is_negative=payload.is_negative,
            include_in_memory=payload.include_in_memory,
            username=user.username,
            skip_existing=payload.skip_existing,
        )
        return {"saved_count": len(saved), "frames": saved}
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc))


@router.post("/samples/{sample_id}/frames/{frame_idx}/copy-previous")
def copy_previous_taught_frame(
    sample_id: int,
    frame_idx: int,
    user: User = Depends(require_roles("admin", "operator")),
    db: Session = Depends(get_db),
):
    s = db.query(TrainerSample).filter(TrainerSample.id == sample_id).first()
    if not s:
        raise HTTPException(status_code=404, detail="Sample not found")
    ann = pipeline_manager.trainer.copy_previous_frame(db, s, frame_idx, username=user.username)
    if ann is None:
        raise HTTPException(status_code=404, detail="No earlier saved frame found to copy from.")
    return pipeline_manager.trainer.serialize_annotation(ann, include_image=False)


class TrackAndLearnRequest(BaseModel):
    start_frame: int = Field(ge=0)
    end_frame: int = Field(ge=0)
    box: dict[str, Any]
    label: str
    labels: list[str] = Field(default_factory=list)
    note: str = ""
    include_in_memory: bool = True
    tracker_type: str = Field(default="csrt", pattern="^(csrt|kcf|mil)$")
    step: int = Field(default=1, ge=1, le=30)
    refine_with_detector: bool = True


@router.post("/samples/{sample_id}/track-and-learn")
def track_and_learn_endpoint(
    sample_id: int,
    payload: TrackAndLearnRequest,
    user: User = Depends(require_roles("admin", "operator")),
    db: Session = Depends(get_db),
):
    s = db.query(TrainerSample).filter(TrainerSample.id == sample_id).first()
    if not s:
        raise HTTPException(status_code=404, detail="Sample not found")
    try:
        return pipeline_manager.trainer.track_and_learn(
            db,
            s,
            start_frame=payload.start_frame,
            end_frame=payload.end_frame,
            box=payload.box,
            label=payload.label,
            labels=payload.labels,
            note=payload.note,
            include_in_memory=payload.include_in_memory,
            tracker_type=payload.tracker_type,
            step=payload.step,
            refine_with_detector=payload.refine_with_detector,
            username=user.username,
        )
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc))


class InterpolateBoxesRequest(BaseModel):
    start_frame: int = Field(ge=0)
    end_frame: int = Field(ge=0)
    start_box: dict[str, Any]
    end_box: dict[str, Any]
    label: str
    labels: list[str] = Field(default_factory=list)
    note: str = ""
    include_in_memory: bool = True


@router.post("/samples/{sample_id}/interpolate-boxes")
def interpolate_boxes_endpoint(
    sample_id: int,
    payload: InterpolateBoxesRequest,
    user: User = Depends(require_roles("admin", "operator")),
    db: Session = Depends(get_db),
):
    s = db.query(TrainerSample).filter(TrainerSample.id == sample_id).first()
    if not s:
        raise HTTPException(status_code=404, detail="Sample not found")
    try:
        return pipeline_manager.trainer.interpolate_boxes(
            db,
            s,
            start_frame=payload.start_frame,
            end_frame=payload.end_frame,
            start_box=payload.start_box,
            end_box=payload.end_box,
            label=payload.label,
            labels=payload.labels,
            note=payload.note,
            include_in_memory=payload.include_in_memory,
            username=user.username,
        )
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc))


class FillBetweenRequest(BaseModel):
    start_frame: int = Field(ge=0)
    end_frame: int = Field(ge=0)
    overwrite_manual: bool = False


@router.get("/samples/{sample_id}/fill-between/latest")
def get_latest_fill_endpoint(
    sample_id: int,
    _: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    return {"batch": pipeline_manager.trainer.get_latest_fill_batch(db, sample_id)}


@router.post("/samples/{sample_id}/fill-between")
def fill_between_endpoint(
    sample_id: int,
    payload: FillBetweenRequest,
    user: User = Depends(require_roles("admin", "operator")),
    db: Session = Depends(get_db),
):
    s = db.query(TrainerSample).filter(TrainerSample.id == sample_id).first()
    if not s:
        raise HTTPException(status_code=404, detail="Sample not found")
    try:
        return pipeline_manager.trainer.fill_between_frames(
            db,
            s,
            start_frame=payload.start_frame,
            end_frame=payload.end_frame,
            overwrite_manual=payload.overwrite_manual,
            username=user.username,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))


@router.post("/samples/{sample_id}/fill-between/undo")
def undo_fill_endpoint(
    sample_id: int,
    _: User = Depends(require_roles("admin", "operator")),
    db: Session = Depends(get_db),
):
    try:
        return pipeline_manager.trainer.undo_last_fill(db, sample_id)
    except ValueError as exc:
        raise HTTPException(status_code=404, detail=str(exc))


@router.post("/test")
def test_against_trainer(
    file: UploadFile = File(...),
    use_gemini: bool = Query(default=True),
    similarity_threshold: float = Query(default=0.80, ge=0.5, le=0.99),
    _: User = Depends(require_roles("admin", "operator")),
    db: Session = Depends(get_db),
):
    ext = Path(file.filename or "test.mp4").suffix.lower()
    if ext not in VIDEO_EXTS and ext not in IMAGE_EXTS:
        raise HTTPException(status_code=400, detail=f"Unsupported file extension: {ext}")
    _ensure_dirs()
    tmp_dir = TRAINER_DIR / "test_tmp"
    tmp_dir.mkdir(parents=True, exist_ok=True)
    dest = tmp_dir / f"{uuid.uuid4().hex}{ext}"
    with dest.open("wb") as out:
        shutil.copyfileobj(file.file, out)
    try:
        return pipeline_manager.trainer.test_media_against_trainer(
            db,
            file_path=dest,
            filename=file.filename or dest.name,
            use_gemini=use_gemini,
            similarity_threshold=similarity_threshold,
        )
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    finally:
        try:
            dest.unlink(missing_ok=True)
        except Exception:
            pass


class BoxItem(BaseModel):
    label: str
    x1: float = Field(ge=0.0, le=1.0)
    y1: float = Field(ge=0.0, le=1.0)
    x2: float = Field(ge=0.0, le=1.0)
    y2: float = Field(ge=0.0, le=1.0)
    confidence: float | None = None
    source: str = "human"


class ApproveFrameRequest(BaseModel):
    label: str
    is_negative: bool = False
    boxes: list[BoxItem] = Field(default_factory=list)
    include_in_memory: bool = True
    decision: str = Field(default="approved", pattern="^(approved|rejected)$")


@router.post("/samples/{sample_id}/frames/{frame_id}/approve")
def approve_frame(
    sample_id: int,
    frame_id: int,
    payload: ApproveFrameRequest,
    user: User = Depends(require_roles("admin", "operator")),
    db: Session = Depends(get_db),
):
    ann = (
        db.query(TrainerFrameAnnotation)
        .filter(TrainerFrameAnnotation.id == frame_id, TrainerFrameAnnotation.sample_id == sample_id)
        .first()
    )
    if not ann:
        raise HTTPException(status_code=404, detail="Frame annotation not found")

    lbl = payload.label.strip().lower() or "normal"
    ann.label = lbl
    ann.is_negative = bool(payload.is_negative or lbl in NEGATIVE_LABELS)
    ann.include_in_memory = bool(payload.include_in_memory)

    if payload.decision == "rejected":
        ann.approved = False
        ann.approval_status = "rejected"
        ann.approved_boxes_json = []
    else:
        valid_boxes = [
            b.model_dump()
            for b in payload.boxes
            if b.x2 > b.x1 and b.y2 > b.y1
        ]
        ann.approved_boxes_json = [] if ann.is_negative else valid_boxes
        ann.approved = True
        ann.approval_status = "approved"
        ann.approved_by = user.username
        ann.approved_at = datetime.now(timezone.utc)
        if ann.sample:
            ann.sample.status = "approved"

    db.commit()
    db.refresh(ann)
    return pipeline_manager.trainer.serialize_annotation(ann, include_image=True)


@router.get("/memory")
def list_memory(_: User = Depends(get_current_user), db: Session = Depends(get_db)):
    rows = (
        db.query(TrainerFrameAnnotation)
        .filter(
            TrainerFrameAnnotation.approved.is_(True),
            TrainerFrameAnnotation.include_in_memory.is_(True),
        )
        .order_by(TrainerFrameAnnotation.approved_at.desc())
        .limit(50)
        .all()
    )
    return [
        {
            "id": a.id,
            "sample_id": a.sample_id,
            "label": a.label,
            "is_negative": a.is_negative,
            "boxes_count": len(a.approved_boxes_json or []),
            "description": a.sample.description if a.sample else "",
            "approved_by": a.approved_by,
            "approved_at": a.approved_at.isoformat() if a.approved_at else None,
            "image_data_url": _encode_file_data_url(Path(a.image_path), max_dim=320),
        }
        for a in rows
    ]


class DatasetBuildRequest(BaseModel):
    task_type: str = Field(default="weapon", pattern="^(weapon|action)$")


@router.post("/dataset/build")
def build_dataset(
    payload: DatasetBuildRequest,
    _: User = Depends(require_roles("admin", "operator")),
    db: Session = Depends(get_db),
):
    try:
        return pipeline_manager.trainer.build_dataset(db, task_type=payload.task_type)
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc))


class TrainRequest(BaseModel):
    task_type: str = Field(default="action", pattern="^(weapon|action)$")
    epochs: int = Field(default=5, ge=1, le=50)


@router.post("/train")
def start_training(payload: TrainRequest, _: User = Depends(require_roles("admin", "operator"))):
    return pipeline_manager.trainer.start_training(task_type=payload.task_type, epochs=payload.epochs)


@router.get("/jobs")
def list_training_jobs(_: User = Depends(get_current_user)):
    return pipeline_manager.trainer.list_jobs()


@router.get("/jobs/{job_id}")
def get_training_job(job_id: str, _: User = Depends(get_current_user)):
    j = pipeline_manager.trainer.get_job(job_id)
    if not j:
        raise HTTPException(status_code=404, detail="Training job not found")
    return j


@router.get("/models")
def list_trainer_models(_: User = Depends(get_current_user), db: Session = Depends(get_db)):
    rows = db.query(TrainerModelVersion).order_by(TrainerModelVersion.created_at.desc()).all()
    return [_serialize_model(r) for r in rows]


@router.post("/models/{model_id}/compare")
def compare_trainer_model(
    model_id: int,
    _: User = Depends(require_roles("admin", "operator")),
    db: Session = Depends(get_db),
):
    try:
        return pipeline_manager.trainer.compare_with_current(db, model_id)
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc))


class ActivateModelRequest(BaseModel):
    user_approved: bool = False


@router.post("/models/{model_id}/activate")
def activate_trainer_model(
    model_id: int,
    payload: ActivateModelRequest,
    user: User = Depends(require_roles("admin")),
    db: Session = Depends(get_db),
):
    try:
        ver = pipeline_manager.trainer.activate_model(db, model_id, user_approved=payload.user_approved)
        log_audit(db, "trainer_model_activated", user=user, resource_type="trainer_model", resource_id=ver.id, details={"version_tag": ver.version_tag})
        return _serialize_model(ver)
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc))


@router.post("/models/{model_id}/rollback")
def rollback_trainer_model(
    model_id: int,
    user: User = Depends(require_roles("admin")),
    db: Session = Depends(get_db),
):
    try:
        ver = pipeline_manager.trainer.rollback_model(db, model_id)
        log_audit(db, "trainer_model_rollback", user=user, resource_type="trainer_model", resource_id=ver.id, details={"version_tag": ver.version_tag})
        return _serialize_model(ver)
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc))
