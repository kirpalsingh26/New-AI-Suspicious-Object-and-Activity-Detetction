from __future__ import annotations

import base64
import shutil
import time
import uuid
from pathlib import Path

import cv2
import numpy as np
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
from app.services.pipeline import pipeline_manager, suppress_conflicting_coco_detections
from app.vision.overlay import render_overlay
from app.vision.sources.discovery import capture_preview_jpeg, discover_cameras
from app.vision.track.bytetrack_tracker import ByteTrackTracker
from app.vision.types import FrameAnalysis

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


@router.get("/discover")
def list_available_webcams(
    probe: bool = Query(default=True),
    _: User = Depends(require_roles("admin", "operator")),
):
    """Discover local cameras with OS index, real name, stable unique_id, and resolution.

    Never steals an active pipeline's camera handle and saves zero snapshots.
    """
    return discover_cameras(
        probe_resolution=probe,
        active_info_by_index=pipeline_manager.active_webcam_info(),
    )


@router.get("/discover/{index}/preview")
def preview_local_webcam(
    index: int,
    _: User = Depends(require_roles("admin", "operator")),
):
    """Return one in-memory JPEG preview frame for the chosen webcam index and immediately release it."""
    if index < 0 or index > 32:
        raise HTTPException(status_code=400, detail="Invalid camera index")
    # If this physical index is already open in a running pipeline, serve its latest frame instead of stealing it
    active_info = pipeline_manager.active_webcam_info()
    if index in active_info:
        cam_id = int(active_info[index]["camera_id"])
        p = pipeline_manager.pipelines.get(cam_id)
        if p:
            jpg = p.render_frame_jpeg(show_boxes=False, show_ids=False, show_skeleton=False, show_hands=False, show_zones=False, show_trails=False)
            if jpg:
                return Response(content=jpg, media_type="image/jpeg")

    jpg, err, code = capture_preview_jpeg(index=index)
    if not jpg:
        raise HTTPException(status_code=code, detail=err)
    return Response(content=jpg, media_type="image/jpeg")


@router.post("", response_model=CameraOut, status_code=status.HTTP_201_CREATED)
def create_camera(payload: CameraCreate, user: User = Depends(require_roles("admin", "operator")), db: Session = Depends(get_db)):
    cam = Camera(**payload.model_dump())
    db.add(cam)
    db.commit()
    db.refresh(cam)
    if cam.enabled:
        ident = (cam.calibration_json or {}).get("webcam_identity") or {}
        pipeline_manager.start_camera(
            cam.id,
            cam.name,
            cam.source_type,
            cam.source_uri,
            cam.detector_mode,
            webcam_name=str(ident.get("name") or ""),
            webcam_unique_id=str(ident.get("unique_id") or ""),
        )
    log_audit(db, "camera_created", user=user, resource_type="camera", resource_id=cam.id, details={"name": cam.name, "source_type": cam.source_type, "detector_mode": cam.detector_mode})
    return cam


@router.post("/upload", response_model=CameraOut, status_code=status.HTTP_201_CREATED)
def upload_video_camera(
    file: UploadFile = File(...),
    name: str = Query(default="Uploaded Video"),
    zone_group: str = Query(default="default"),
    detector_mode: str = Query(default="cctv", pattern="^(cctv|aerial)$"),
    auto_deep_analysis: bool = Query(default=True),
    use_gemini: bool = Query(default=True),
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
    # Feature 3: Automatically run Deep Analysis after every video upload (with queue & cache reuse)
    if auto_deep_analysis:
        use_gem = use_gemini and bool(config_manager.get("models.gemini_verifier.enabled", False))
        pipeline_manager.deep_analyzer.start(camera_id=cam.id, video_path=str(dest), use_gemini=use_gem)
    log_audit(
        db,
        "video_uploaded",
        user=user,
        resource_type="camera",
        resource_id=cam.id,
        details={"filename": file.filename, "auto_deep_analysis": auto_deep_analysis},
    )
    return cam


SUPPORTED_PHOTO_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}
HEIC_PHOTO_EXTENSIONS = {".heic", ".heif"}
MAX_PHOTO_BYTES = 20 * 1024 * 1024  # 20 MB
MAX_PHOTO_PIXELS = 40_000_000  # 40 MP safety cap against decompression bombs
_HEIC_BRANDS = (b"heic", b"heix", b"hevc", b"hevx", b"mif1", b"msf1", b"heim", b"heis")


def _looks_like_heic(raw: bytes) -> bool:
    return len(raw) >= 12 and raw[4:8] == b"ftyp" and raw[8:12].lower() in _HEIC_BRANDS


@router.post("/analyze-photo")
def analyze_uploaded_photo(
    file: UploadFile = File(...),
    blur_faces: bool = Query(default=False),
    detector_mode: str = Query(default="cctv", pattern="^(cctv|aerial)$"),
    user: User = Depends(require_roles("admin", "operator")),
    db: Session = Depends(get_db),
):
    """Upload a still photo on Live Surveillance and run the exact same detection/weapon pipeline."""
    ext = Path(file.filename or "photo.jpg").suffix.lower()
    if ext in HEIC_PHOTO_EXTENSIONS or (file.content_type or "").lower() in {"image/heic", "image/heif"}:
        raise HTTPException(
            status_code=400,
            detail="HEIC/HEIF photos are not supported. Please convert to JPG, PNG, or WEBP and upload again.",
        )
    if ext not in SUPPORTED_PHOTO_EXTENSIONS:
        raise HTTPException(
            status_code=400,
            detail=f"Unsupported image format ({ext or 'unknown'}). Supported formats: JPG, PNG, WEBP, BMP.",
        )

    raw_bytes = file.file.read(MAX_PHOTO_BYTES + 1)
    if not raw_bytes:
        raise HTTPException(status_code=400, detail="Uploaded image file is empty.")
    if len(raw_bytes) > MAX_PHOTO_BYTES:
        max_mb = MAX_PHOTO_BYTES // (1024 * 1024)
        raise HTTPException(
            status_code=413,
            detail=f"Photo is too large (max {max_mb} MB). Please resize or compress it and try again.",
        )
    if _looks_like_heic(raw_bytes):
        raise HTTPException(
            status_code=400,
            detail="This file appears to be HEIC/HEIF format (even if renamed). Please convert it to JPG, PNG, or WEBP.",
        )

    arr = np.frombuffer(raw_bytes, dtype=np.uint8)
    try:
        frame = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    except cv2.error:
        frame = None
    if frame is None or frame.size == 0:
        raise HTTPException(
            status_code=400,
            detail="Could not decode image file. It may be corrupted or not a valid JPG, PNG, WEBP, or BMP image.",
        )

    h, w = frame.shape[:2]
    if w * h > MAX_PHOTO_PIXELS:
        raise HTTPException(
            status_code=413,
            detail=f"Photo dimensions ({w}×{h}) are too large to analyze safely (max 40 megapixels). Please resize it and try again.",
        )

    uploads_dir = config_manager.resolve_path(str(config_manager.get("system.uploads_dir", "data/uploads")))
    uploads_dir.mkdir(parents=True, exist_ok=True)
    saved_name = f"photo_{uuid.uuid4().hex}{ext}"
    (uploads_dir / saved_name).write_bytes(raw_bytes)

    t0 = time.perf_counter()
    ts = time.time()
    active_detector = pipeline_manager.aerial_detector if detector_mode == "aerial" else pipeline_manager.detector
    detections = active_detector.detect(frame)
    # Run fresh tracker for single-image IDs without disturbing active cameras
    tracker = ByteTrackTracker()
    tracks = tracker.update(frame, detections, ts)
    suppressed_count = 0
    raw_weapon_candidates: list[dict[str, object]] = []
    if detector_mode == "aerial":
        weapons = []
    else:
        pipeline_manager.pose.estimate(frame, tracks)
        pipeline_manager.hands.analyze(frame, tracks, detections)
        pipeline_manager.face.analyze(frame, tracks)
        photo_tracking_id = -(uuid.uuid4().int & 0x7FFFFFFF)
        try:
            weapons = pipeline_manager.weapons.detect(
                frame,
                detections,
                tracks,
                camera_id=photo_tracking_id,
                raw_out=raw_weapon_candidates,
            )
        finally:
            pipeline_manager.weapons.reset_camera(photo_tracking_id, reset_ids=True)
        before_n = len(detections)
        detections, tracks = suppress_conflicting_coco_detections(detections, tracks, weapons)
        suppressed_count = max(0, before_n - len(detections))

    inf_ms = (time.perf_counter() - t0) * 1000.0
    persons = [t for t in tracks if t.class_name in {"person", "pedestrian", "people"}]
    analysis = FrameAnalysis(
        camera_id=0,
        timestamp=ts,
        frame_index=0,
        width=w,
        height=h,
        fps=0.0,
        inference_ms=inf_ms,
        detections=detections,
        tracks=tracks,
        weapons=weapons,
        crowd_count=len(persons),
        mean_speed=0.0,
        anomaly_score=None,
        events=[],
    )
    overlay = render_overlay(frame, analysis, zones=[], blur_faces=blur_faces)
    ok, buf = cv2.imencode(".jpg", overlay, [int(cv2.IMWRITE_JPEG_QUALITY), 88])
    if not ok:
        raise HTTPException(status_code=500, detail="Failed encoding annotated image")

    object_counts: dict[str, int] = {}
    for d in detections:
        object_counts[d.class_name] = object_counts.get(d.class_name, 0) + 1
    weapon_payload = [
        {
            "class_name": wp.class_name,
            "group_type": wp.group_type,
            "length_class": wp.length_class,
            "confidence": round(float(wp.confidence), 3),
            "object_id": wp.object_id,
            "linked_track_id": wp.linked_track_id,
            "linked_hand": wp.linked_hand,
            "source_model": wp.source_model,
            "class_scores": wp.class_scores,
            "review_required": wp.review_required,
            "severity": "critical" if wp.group_type == "firearm" else "high",
        }
        for wp in weapons
    ]
    highest_severity = "none"
    if any(wp["severity"] == "critical" for wp in weapon_payload):
        highest_severity = "critical"
    elif weapon_payload:
        highest_severity = "high"

    log_audit(db, "photo_analyzed", user=user, resource_type="photo", details={"filename": file.filename, "weapons": len(weapons)})
    return {
        "filename": file.filename or saved_name,
        "saved_name": saved_name,
        "width": w,
        "height": h,
        "detector_mode": detector_mode,
        "inference_ms": round(inf_ms, 1),
        "people_count": len(persons),
        "suppressed_coco_count": suppressed_count,
        "weapon_model": pipeline_manager.weapons.health().version,
        "weapon_model_status": pipeline_manager.weapons.health().status,
        "annotated_image_data_url": "data:image/jpeg;base64," + base64.b64encode(buf.tobytes()).decode("ascii"),
        "detections": [
            {
                "class_name": d.class_name,
                "confidence": round(float(d.confidence), 3),
                "bbox": [round(float(x), 1) for x in d.bbox],
            }
            for d in detections
        ],
        "weapons": weapon_payload,
        "raw_weapon_candidates": raw_weapon_candidates,
        "summary": {
            "total_objects": len(detections),
            "people_count": len(persons),
            "weapon_count": len(weapon_payload),
            "highest_severity": highest_severity,
            "object_counts": object_counts,
        },
    }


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
        ident = (cam.calibration_json or {}).get("webcam_identity") or {}
        pipeline_manager.start_camera(
            cam.id,
            cam.name,
            cam.source_type,
            cam.source_uri,
            cam.detector_mode,
            webcam_name=str(ident.get("name") or ""),
            webcam_unique_id=str(ident.get("unique_id") or ""),
        )
    else:
        pipeline_manager.stop_camera(cam.id)
    log_audit(db, "camera_updated", user=user, resource_type="camera", resource_id=cam.id, details={"detector_mode": cam.detector_mode})
    return cam


@router.post("/{camera_id}/stop")
def stop_camera_endpoint(
    camera_id: int,
    user: User = Depends(require_roles("admin", "operator")),
    db: Session = Depends(get_db),
):
    cam = db.query(Camera).filter(Camera.id == camera_id).first()
    if not cam:
        raise HTTPException(status_code=404, detail="Camera not found")
    pipeline_manager.stop_camera(camera_id)
    cam.status = "offline"
    cam.enabled = False
    db.commit()
    log_audit(db, "camera_stopped", user=user, resource_type="camera", resource_id=camera_id)
    return {"camera_id": camera_id, "status": "offline", "enabled": False}


@router.post("/{camera_id}/start")
def start_camera_endpoint(
    camera_id: int,
    user: User = Depends(require_roles("admin", "operator")),
    db: Session = Depends(get_db),
):
    cam = db.query(Camera).filter(Camera.id == camera_id).first()
    if not cam:
        raise HTTPException(status_code=404, detail="Camera not found")
    cam.enabled = True
    db.commit()
    ident = (cam.calibration_json or {}).get("webcam_identity") or {}
    pipeline_manager.start_camera(
        cam.id,
        cam.name,
        cam.source_type,
        cam.source_uri,
        cam.detector_mode,
        webcam_name=str(ident.get("name") or ""),
        webcam_unique_id=str(ident.get("unique_id") or ""),
    )
    log_audit(db, "camera_started", user=user, resource_type="camera", resource_id=camera_id)
    return {"camera_id": camera_id, "status": "starting", "enabled": True}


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


class LiveGeminiRequest(BaseModel):
    enabled: bool
    interval_s: float | None = Field(default=None, ge=5.0, le=300.0)
    cooldown_s: float | None = Field(default=None, ge=5.0, le=300.0)


@router.get("/{camera_id}/live-gemini")
def get_live_gemini_state(camera_id: int, _: User = Depends(get_current_user)):
    p = pipeline_manager.pipelines.get(camera_id)
    if not p:
        quota = pipeline_manager.gemini_verifier.quota_snapshot()
        return {
            "camera_id": camera_id,
            "enabled": False,
            "status": "off",
            "display": "Camera offline",
            "sending": False,
            "persons": [],
            "disagreements_count": 0,
            **quota,
        }
    return {"camera_id": camera_id, **p.get_live_gemini_state()}


@router.post("/{camera_id}/live-gemini")
def toggle_live_gemini(
    camera_id: int,
    payload: LiveGeminiRequest,
    user: User = Depends(require_roles("admin", "operator")),
    db: Session = Depends(get_db),
):
    p = pipeline_manager.pipelines.get(camera_id)
    if not p:
        raise HTTPException(status_code=404, detail="Camera pipeline not running")
    state = p.set_live_gemini(
        enabled=payload.enabled,
        interval_s=payload.interval_s,
        cooldown_s=payload.cooldown_s,
    )
    log_audit(
        db,
        "live_gemini_toggled",
        user=user,
        resource_type="camera",
        resource_id=camera_id,
        details={"enabled": payload.enabled, "interval_s": state["interval_s"], "cooldown_s": state["cooldown_s"]},
    )
    return {"camera_id": camera_id, **state}


@router.get("/{camera_id}/timeline")
def camera_timeline(camera_id: int, _: User = Depends(get_current_user)):
    p = pipeline_manager.pipelines.get(camera_id)
    if not p:
        return {"source_type": "unknown", "supports_seek": False, "duration_s": 0, "current_time_s": 0, "paused": False, "loop_enabled": False}
    return p.capture.timeline_state()


@router.post("/{camera_id}/deep-analysis")
def start_deep_analysis(
    camera_id: int,
    use_gemini: bool = Query(default=True),
    force: bool = Query(default=False),
    _: User = Depends(require_roles("admin", "operator")),
    db: Session = Depends(get_db),
):
    cam = db.query(Camera).filter(Camera.id == camera_id).first()
    if not cam:
        raise HTTPException(status_code=404, detail="Camera not found")
    if cam.source_type != "file":
        raise HTTPException(status_code=400, detail="Deep Analysis is only available for uploaded video files.")
    if force:
        return pipeline_manager.deep_analyzer.start(camera_id=cam.id, video_path=cam.source_uri, use_gemini=use_gemini, force=True)
    return pipeline_manager.deep_analyzer.start(camera_id=cam.id, video_path=cam.source_uri, use_gemini=use_gemini)


@router.post("/{camera_id}/deep-analysis/cancel")
def cancel_deep_analysis(
    camera_id: int,
    _: User = Depends(require_roles("admin", "operator")),
    db: Session = Depends(get_db),
):
    cam = db.query(Camera).filter(Camera.id == camera_id).first()
    if not cam:
        raise HTTPException(status_code=404, detail="Camera not found")
    return pipeline_manager.deep_analyzer.cancel(camera_id)


@router.get("/{camera_id}/deep-analysis")
def get_deep_analysis(camera_id: int, _: User = Depends(get_current_user)):
    st = pipeline_manager.deep_analyzer.get_state(camera_id)
    q = pipeline_manager.deep_analyzer.get_queue_status()
    if not st:
        return {
            "status": "idle",
            "camera_id": camera_id,
            "progress_pct": 0,
            "final_objects": [],
            "final_persons": [],
            "timeline": [],
            "queue_length": q["queue_length"],
        }
    return {**st, "queue_length": q["queue_length"]}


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
        last_seq = -1
        is_live = p.source_type != "file"
        while not p._stop.is_set() and pipeline_manager.pipelines.get(camera_id) is p:
            if is_live:
                cur_seq = p.capture.latest_live_seq
                if cur_seq == last_seq:
                    time.sleep(0.012)
                    continue
                last_seq = cur_seq
            jpg = p.render_frame_jpeg(boxes, ids, skeleton, hands, zones, trails, blur_faces)
            if jpg:
                yield b"--frame\r\nContent-Type: image/jpeg\r\n\r\n" + jpg + b"\r\n"
            time.sleep(0.02 if is_live else 0.06)

    return StreamingResponse(
        gen(),
        media_type="multipart/x-mixed-replace; boundary=frame",
        headers={
            "Cache-Control": "no-store, no-cache, must-revalidate, max-age=0",
            "Pragma": "no-cache",
            "X-Accel-Buffering": "no",
        },
    )
