from __future__ import annotations

import csv
import io
from datetime import datetime, timezone
from pathlib import Path

from fastapi import APIRouter, Depends, HTTPException, Query, status
from fastapi.responses import FileResponse, StreamingResponse
from sqlalchemy.orm import Session, joinedload

from app.api.deps import get_current_user, require_roles
from app.db.database import get_db
from app.db.models import Alert, Camera, EventRecord, Evidence, Review, User
from app.schemas.common import AlertOut, ReviewCreate, ReviewOut
from app.services.audit import log_audit
from app.services.pipeline import pipeline_manager

router = APIRouter(prefix="/api/incidents", tags=["incidents"])


@router.get("", response_model=dict)
def list_incidents(
    severity: str | None = Query(default=None),
    status_filter: str | None = Query(default=None, alias="status"),
    event_type: str | None = Query(default=None),
    camera_id: int | None = Query(default=None),
    page: int = Query(default=1, ge=1),
    page_size: int = Query(default=20, ge=1, le=100),
    _: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    q = (
        db.query(Alert)
        .join(EventRecord, Alert.event_id == EventRecord.id)
        .options(joinedload(Alert.event), joinedload(Alert.evidence), joinedload(Alert.reviews))
    )
    if severity:
        q = q.filter(Alert.severity == severity)
    if status_filter:
        q = q.filter(Alert.status == status_filter)
    if event_type:
        q = q.filter(EventRecord.event_type == event_type)
    if camera_id is not None:
        q = q.filter(Alert.camera_id == camera_id)

    total = q.count()
    items = (
        q.order_by(Alert.created_at.desc())
        .offset((page - 1) * page_size)
        .limit(page_size)
        .all()
    )
    cam_ids = {a.camera_id for a in items}
    cam_types = {
        c.id: c.source_type
        for c in db.query(Camera).filter(Camera.id.in_(cam_ids)).all()
    } if cam_ids else {}

    serialized = []
    for a in items:
        d = AlertOut.model_validate(a).model_dump(mode="json")
        d["camera_source_type"] = cam_types.get(a.camera_id)
        serialized.append(d)

    return {
        "total": total,
        "page": page,
        "page_size": page_size,
        "items": serialized,
    }


@router.get("/export")
def export_incidents_csv(
    severity: str | None = Query(default=None),
    status_filter: str | None = Query(default=None, alias="status"),
    _: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    q = db.query(Alert).join(EventRecord, Alert.event_id == EventRecord.id).options(joinedload(Alert.event))
    if severity:
        q = q.filter(Alert.severity == severity)
    if status_filter:
        q = q.filter(Alert.status == status_filter)
    rows = q.order_by(Alert.created_at.desc()).limit(2000).all()

    buf = io.StringIO()
    writer = csv.writer(buf)
    writer.writerow(["alert_id", "created_at", "camera_id", "event_type", "severity", "confidence", "status", "title", "summary", "correlation_group"])
    for a in rows:
        writer.writerow([
            a.id,
            a.created_at.isoformat(),
            a.camera_id,
            a.event.event_type,
            a.severity,
            a.event.confidence,
            a.status,
            a.title,
            a.message,
            a.event.correlation_group_id or "",
        ])
    buf.seek(0)
    return StreamingResponse(
        iter([buf.getvalue()]),
        media_type="text/csv",
        headers={"Content-Disposition": "attachment; filename=incidents_export.csv"},
    )


@router.get("/{alert_id}", response_model=AlertOut)
def get_incident(alert_id: int, _: User = Depends(get_current_user), db: Session = Depends(get_db)):
    a = (
        db.query(Alert)
        .options(joinedload(Alert.event), joinedload(Alert.evidence), joinedload(Alert.reviews))
        .filter(Alert.id == alert_id)
        .first()
    )
    if not a:
        raise HTTPException(status_code=404, detail="Incident not found")
    cam = db.query(Camera).filter(Camera.id == a.camera_id).first()
    out = AlertOut.model_validate(a)
    out.camera_source_type = cam.source_type if cam else None
    return out


@router.post("/{alert_id}/acknowledge", response_model=AlertOut)
def acknowledge_alert(
    alert_id: int,
    user: User = Depends(require_roles("admin", "operator")),
    db: Session = Depends(get_db),
):
    a = db.query(Alert).options(joinedload(Alert.event), joinedload(Alert.evidence), joinedload(Alert.reviews)).filter(Alert.id == alert_id).first()
    if not a:
        raise HTTPException(status_code=404, detail="Incident not found")
    a.status = "acknowledged"
    a.acknowledged_by = user.id
    a.acknowledged_at = datetime.now(timezone.utc)
    db.commit()
    db.refresh(a)
    log_audit(db, "alert_acknowledged", user=user, resource_type="alert", resource_id=a.id)
    pipeline_manager.ws_hub.broadcast("alert_updated", {"id": a.id, "status": a.status})
    return a


@router.post("/{alert_id}/review", response_model=ReviewOut, status_code=status.HTTP_201_CREATED)
def review_incident(
    alert_id: int,
    payload: ReviewCreate,
    user: User = Depends(require_roles("admin", "operator")),
    db: Session = Depends(get_db),
):
    a = db.query(Alert).options(joinedload(Alert.event)).filter(Alert.id == alert_id).first()
    if not a:
        raise HTTPException(status_code=404, detail="Incident not found")
    rev = Review(
        alert_id=a.id,
        user_id=user.id,
        username=user.username,
        decision=payload.decision,
        notes=payload.notes,
    )
    db.add(rev)
    a.status = payload.decision
    a.acknowledged_by = a.acknowledged_by or user.id
    a.acknowledged_at = a.acknowledged_at or datetime.now(timezone.utc)
    db.commit()
    db.refresh(rev)

    # Adaptive anomaly threshold update when operator reviews an anomaly alert
    new_thresh = None
    if a.event.event_type == "anomaly" and payload.decision in {"verified", "false_alarm"}:
        new_thresh = pipeline_manager.anomaly.adapt_threshold(payload.decision)

    log_audit(
        db,
        "alert_reviewed",
        user=user,
        resource_type="alert",
        resource_id=a.id,
        details={"decision": payload.decision, "notes": payload.notes, "adaptive_threshold": new_thresh},
    )
    pipeline_manager.ws_hub.broadcast("alert_updated", {"id": a.id, "status": a.status})
    return rev


@router.get("/evidence/{filename}")
def get_evidence_file(filename: str, _: User = Depends(get_current_user), db: Session = Depends(get_db)):
    # Prevent path traversal
    safe_name = Path(filename).name
    if safe_name != filename or ".." in filename:
        raise HTTPException(status_code=400, detail="Invalid filename")
    path = pipeline_manager.evidence.evidence_dir() / safe_name
    if not path.exists():
        raise HTTPException(status_code=404, detail="Evidence file not found")
    media = "video/mp4" if safe_name.endswith(".mp4") else "image/jpeg"
    return FileResponse(path, media_type=media)
