from __future__ import annotations

import shutil
import time
import uuid
from pathlib import Path

from fastapi import APIRouter, Depends, File, HTTPException, Query, UploadFile, status
from fastapi.responses import Response, StreamingResponse
from pydantic import BaseModel, Field
from sqlalchemy.orm import Session

from app.api.deps import get_current_user, require_roles
from app.core.config import config_manager
from app.db.database import get_db
from app.db.models import Camera, User
from app.schemas.common import CameraCreate, CameraOut, CameraUpdate
from app.services.audit import log_audit
from app.services.pipeline import pipeline_manager

router = APIRouter(prefix="/api/cameras", tags=["cameras"])


@router.get("", response_model=list[CameraOut])
def list_cameras(_: User = Depends(get_current_user), db: Session = Depends(get_db)):
    cams = db.query(Camera).order_by(Camera.id.asc()).all()
    for c in cams:
        p = pipeline_manager.pipelines.get(c.id)
        if p:
            c.status = p.capture.status
            c.fps = p.fps
            c.width = p.capture.width
            c.height = p.capture.height
    return cams


@router.post("", response_model=CameraOut, status_code=status.HTTP_201_CREATED)
def create_camera(payload: CameraCreate, user: User = Depends(require_roles("admin", "operator")), db: Session = Depends(get_db)):
    cam = Camera(**payload.model_dump())
    db.add(cam)
    db.commit()
    db.refresh(cam)
    if cam.enabled:
        pipeline_manager.start_camera(cam.id, cam.name, cam.source_type, cam.source_uri, cam.detector_mode)
    log_audit(db, "camera_created", user=user, resource_type="camera", resource_id=cam.id, details={"name": cam.name, "source_type": cam.source_type, "detector_mode": cam.detector_mode})
    return cam


@router.post("/upload", response_model=CameraOut, status_code=status.HTTP_201_CREATED)
def upload_video_camera(
    file: UploadFile = File(...),
    name: str = Query(default="Uploaded Video"),
    zone_group: str = Query(default="default"),
    detector_mode: str = Query(default="cctv", pattern="^(cctv|aerial)$"),
    user: User = Depends(require_roles("admin", "operator")),
    db: Session = Depends(get_db),
):
    ext = Path(file.filename or "video.mp4").suffix.lower()
    if ext not in {".mp4", ".avi", ".mov", ".mkv", ".webm"}:
        raise HTTPException(status_code=400, detail=f"Unsupported video extension: {ext}")
    uploads_dir = config_manager.resolve_path(str(config_manager.get("system.uploads_dir", "data/uploads")))
    uploads_dir.mkdir(parents=True, exist_ok=True)
    saved_name = f"{uuid.uuid4().hex}{ext}"
    dest = uploads_dir / saved_name
    with dest.open("wb") as out:
        shutil.copyfileobj(file.file, out)

    cam = Camera(
        name=name or (file.filename or "Uploaded Video"),
        source_type="file",
        source_uri=str(dest),
        location="Uploaded File",
        zone_group=zone_group,
        detector_mode=detector_mode,
        enabled=True,
        status="offline",
    )
    db.add(cam)
    db.commit()
    db.refresh(cam)
    pipeline_manager.start_camera(cam.id, cam.name, cam.source_type, cam.source_uri, cam.detector_mode)
    log_audit(db, "video_uploaded", user=user, resource_type="camera", resource_id=cam.id, details={"filename": file.filename})
    return cam


@router.patch("/{camera_id}", response_model=CameraOut)
def update_camera(
    camera_id: int,
    payload: CameraUpdate,
    user: User = Depends(require_roles("admin", "operator")),
    db: Session = Depends(get_db),
):
    cam = db.query(Camera).filter(Camera.id == camera_id).first()
    if not cam:
        raise HTTPException(status_code=404, detail="Camera not found")
    for k, v in payload.model_dump(exclude_unset=True).items():
        setattr(cam, k, v)
    db.commit()
    db.refresh(cam)
    if cam.enabled:
        pipeline_manager.start_camera(cam.id, cam.name, cam.source_type, cam.source_uri, cam.detector_mode)
    else:
        pipeline_manager.stop_camera(cam.id)
    log_audit(db, "camera_updated", user=user, resource_type="camera", resource_id=cam.id, details={"detector_mode": cam.detector_mode})
    return cam


@router.delete("/{camera_id}", status_code=status.HTTP_204_NO_CONTENT)
def delete_camera(camera_id: int, user: User = Depends(require_roles("admin")), db: Session = Depends(get_db)):
    cam = db.query(Camera).filter(Camera.id == camera_id).first()
    if not cam:
        raise HTTPException(status_code=404, detail="Camera not found")
    pipeline_manager.stop_camera(camera_id)
    db.delete(cam)
    db.commit()
    log_audit(db, "camera_deleted", user=user, resource_type="camera", resource_id=camera_id)
    return Response(status_code=status.HTTP_204_NO_CONTENT)


@router.get("/{camera_id}/state")
def camera_live_state(camera_id: int, _: User = Depends(get_current_user)):
    p = pipeline_manager.pipelines.get(camera_id)
    if not p:
        return {"camera_id": camera_id, "status": "offline", "tracks": [], "weapons": [], "events": []}
    return p.latest_analysis or {"camera_id": camera_id, "status": p.capture.status, "tracks": [], "weapons": [], "events": []}


@router.get("/{camera_id}/timeline")
def camera_timeline(camera_id: int, _: User = Depends(get_current_user)):
    p = pipeline_manager.pipelines.get(camera_id)
    if not p:
        return {"source_type": "unknown", "supports_seek": False, "duration_s": 0, "current_time_s": 0, "paused": False, "loop_enabled": False}
    return p.capture.timeline_state()


class PlaybackRequest(BaseModel):
    action: str = Field(pattern="^(play|pause|toggle_play|seek|step_prev|step_next|set_loop|clear_loop|set_speed)$")
    time_s: float | None = Field(default=None, ge=0.0)
    speed: float | None = Field(default=None, gt=0.0, le=4.0)
    loop_enabled: bool | None = None
    loop_start_s: float | None = Field(default=None, ge=0.0)
    loop_end_s: float | None = Field(default=None, ge=0.0)


@router.post("/{camera_id}/playback")
def camera_playback(
    camera_id: int,
    payload: PlaybackRequest,
    _: User = Depends(get_current_user),
):
    p = pipeline_manager.pipelines.get(camera_id)
    if not p:
        raise HTTPException(status_code=404, detail="Camera pipeline not running")
    if p.capture.source_type != "file":
        raise HTTPException(status_code=400, detail="Playback/A-B loop is only available for uploaded video files.")

    act = payload.action
    try:
        if act == "play":
            return p.capture.set_paused(False)
        if act == "pause":
            return p.capture.set_paused(True)
        if act == "toggle_play":
            return p.capture.set_paused(not p.capture.paused)
        if act == "seek":
            if payload.time_s is None:
                raise HTTPException(status_code=400, detail="time_s required for seek")
            return p.capture.seek_seconds(payload.time_s)
        if act == "step_prev":
            return p.capture.step_frames(-1)
        if act == "step_next":
            return p.capture.step_frames(1)
        if act == "set_speed":
            if payload.speed is None:
                raise HTTPException(status_code=400, detail="speed required for set_speed")
            return p.capture.set_speed(payload.speed)
        if act == "set_loop":
            return p.capture.set_ab_loop(
                payload.loop_enabled,
                payload.loop_start_s,
                payload.loop_end_s,
            )
        if act == "clear_loop":
            return p.capture.clear_ab_loop()
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    return p.capture.timeline_state()


@router.get("/{camera_id}/snapshot")
def camera_snapshot(
    camera_id: int,
    boxes: bool = True,
    ids: bool = True,
    skeleton: bool = True,
    hands: bool = True,
    zones: bool = True,
    trails: bool = True,
    blur_faces: bool | None = None,
    _: User = Depends(get_current_user),
):
    p = pipeline_manager.pipelines.get(camera_id)
    if not p:
        raise HTTPException(status_code=404, detail="Camera pipeline not running")
    jpg = p.render_frame_jpeg(boxes, ids, skeleton, hands, zones, trails, blur_faces)
    if not jpg:
        raise HTTPException(status_code=503, detail="No frame available yet")
    return Response(content=jpg, media_type="image/jpeg")


@router.get("/{camera_id}/stream")
def camera_mjpeg_stream(
    camera_id: int,
    boxes: bool = True,
    ids: bool = True,
    skeleton: bool = True,
    hands: bool = True,
    zones: bool = True,
    trails: bool = True,
    blur_faces: bool | None = None,
    _: User = Depends(get_current_user),
):
    p = pipeline_manager.pipelines.get(camera_id)
    if not p:
        raise HTTPException(status_code=404, detail="Camera pipeline not running")

    def gen():
        while True:
            jpg = p.render_frame_jpeg(boxes, ids, skeleton, hands, zones, trails, blur_faces)
            if jpg:
                yield b"--frame\r\nContent-Type: image/jpeg\r\n\r\n" + jpg + b"\r\n"
            time.sleep(0.1)

    return StreamingResponse(gen(), media_type="multipart/x-mixed-replace; boundary=frame")
