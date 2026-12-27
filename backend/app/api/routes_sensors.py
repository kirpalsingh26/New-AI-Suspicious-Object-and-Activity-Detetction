from __future__ import annotations

import random
from datetime import datetime, timezone

from fastapi import APIRouter, Depends, HTTPException, Query, status
from sqlalchemy.orm import Session

from app.api.deps import get_current_user, require_roles, verify_esp32_key
from app.db.database import get_db
from app.db.models import Sensor, SensorReading, User
from app.schemas.common import SensorCreate, SensorOut, SensorReadingIn, SensorReadingOut
from app.services.audit import log_audit
from app.services.pipeline import pipeline_manager

router = APIRouter(prefix="/api/sensors", tags=["sensors"])


def is_test_or_simulated_device(device_id: str) -> bool:
    normalized = (device_id or "").strip().lower()
    return "test" in normalized or normalized.startswith("sim")


def _ingest_reading(db: Session, payload: SensorReadingIn) -> SensorReading:
    test_or_simulated = is_test_or_simulated_device(payload.device_id)
    payload.is_simulated = bool(payload.is_simulated or test_or_simulated)
    sensor = db.query(Sensor).filter(Sensor.device_id == payload.device_id).first()
    if not sensor:
        sensor = Sensor(
            device_id=payload.device_id,
            name=f"Simulated Sensor {payload.device_id}" if payload.is_simulated else f"ESP32 {payload.device_id}",
            sensor_type="multi",
            camera_id=payload.camera_id,
            zone_name=payload.zone_name or "default",
            is_simulated=payload.is_simulated,
            status="online",
        )
        db.add(sensor)
        db.commit()
        db.refresh(sensor)

    sensor.status = "online"
    sensor.is_simulated = payload.is_simulated or sensor.is_simulated
    sensor.last_seen_at = datetime.now(timezone.utc)
    if payload.zone_name:
        sensor.zone_name = payload.zone_name
    if payload.camera_id is not None:
        sensor.camera_id = payload.camera_id

    reading = SensorReading(
        sensor_id=sensor.id,
        camera_id=sensor.camera_id,
        zone_name=sensor.zone_name,
        motion_detected=payload.motion_detected,
        distance_cm=payload.distance_cm,
        value_json=payload.value_json,
        is_simulated=payload.is_simulated,
    )
    db.add(reading)
    db.commit()
    db.refresh(reading)

    pipeline_manager.ws_hub.broadcast(
        "sensor",
        {
            "id": reading.id,
            "sensor_id": sensor.id,
            "device_id": sensor.device_id,
            "camera_id": reading.camera_id,
            "zone_name": reading.zone_name,
            "motion_detected": reading.motion_detected,
            "distance_cm": reading.distance_cm,
            "is_simulated": reading.is_simulated,
            "timestamp": reading.timestamp.isoformat(),
        },
    )
    return reading


@router.get("", response_model=list[SensorOut])
def list_sensors(_: User = Depends(get_current_user), db: Session = Depends(get_db)):
    sensors = db.query(Sensor).order_by(Sensor.id.asc()).all()
    now = datetime.now(timezone.utc)
    changed = False
    for s in sensors:
        if is_test_or_simulated_device(s.device_id) and not s.is_simulated:
            s.is_simulated = True
            changed = True
        if s.last_seen_at:
            dt = (now - s.last_seen_at.replace(tzinfo=timezone.utc) if s.last_seen_at.tzinfo is None else now - s.last_seen_at).total_seconds()
            if dt > 30:
                s.status = "offline"
    if changed:
        db.commit()
    return sensors


@router.post("", response_model=SensorOut, status_code=status.HTTP_201_CREATED)
def register_sensor(payload: SensorCreate, user: User = Depends(require_roles("admin", "operator")), db: Session = Depends(get_db)):
    if db.query(Sensor).filter(Sensor.device_id == payload.device_id).first():
        raise HTTPException(status_code=400, detail="Sensor device_id already registered")
    data = payload.model_dump()
    if is_test_or_simulated_device(payload.device_id):
        data["is_simulated"] = True
    s = Sensor(**data, status="offline")
    db.add(s)
    db.commit()
    db.refresh(s)
    log_audit(db, "sensor_registered", user=user, resource_type="sensor", resource_id=s.id, details={"device_id": s.device_id, "simulated": s.is_simulated})
    return s


@router.get("/readings", response_model=list[SensorReadingOut])
def list_readings(
    sensor_id: int | None = Query(default=None),
    zone_name: str | None = Query(default=None),
    limit: int = Query(default=50, ge=1, le=500),
    _: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    q = db.query(SensorReading)
    if sensor_id is not None:
        q = q.filter(SensorReading.sensor_id == sensor_id)
    if zone_name:
        q = q.filter(SensorReading.zone_name == zone_name)
    readings = q.order_by(SensorReading.timestamp.desc()).limit(limit).all()
    sensor_ids = {reading.sensor_id for reading in readings}
    test_sensor_ids = {
        sensor.id
        for sensor in db.query(Sensor).filter(Sensor.id.in_(sensor_ids)).all()
        if is_test_or_simulated_device(sensor.device_id)
    }
    changed = False
    for reading in readings:
        if reading.sensor_id in test_sensor_ids and not reading.is_simulated:
            reading.is_simulated = True
            changed = True
    if changed:
        db.commit()
    return readings


@router.post("/ingest", response_model=SensorReadingOut, status_code=status.HTTP_201_CREATED)
def esp32_ingest(
    payload: SensorReadingIn,
    _key: str = Depends(verify_esp32_key),
    db: Session = Depends(get_db),
):
    """Authenticated HTTP endpoint for real ESP32 devices (Header: X-Device-Key)."""
    payload.is_simulated = bool(payload.is_simulated or is_test_or_simulated_device(payload.device_id))
    return _ingest_reading(db, payload)


@router.post("/simulate", response_model=SensorReadingOut, status_code=status.HTTP_201_CREATED)
def simulate_sensor_event(
    device_id: str = Query(default="sim-esp32-01"),
    zone_name: str = Query(default="default"),
    camera_id: int | None = Query(default=None),
    motion_detected: bool = Query(default=True),
    distance_cm: float | None = Query(default=None),
    user: User = Depends(require_roles("admin", "operator")),
    db: Session = Depends(get_db),
):
    """Explicitly labeled sensor simulator endpoint when physical ESP32 hardware is absent."""
    dist = distance_cm if distance_cm is not None else round(random.uniform(45.0, 120.0), 1)
    reading = _ingest_reading(
        db,
        SensorReadingIn(
            device_id=device_id,
            zone_name=zone_name,
            camera_id=camera_id,
            motion_detected=motion_detected,
            distance_cm=dist,
            value_json={"source": "ui_simulator", "note": "Clearly labeled simulated reading"},
            is_simulated=True,
        ),
    )
    log_audit(db, "sensor_simulated", user=user, resource_type="sensor_reading", resource_id=reading.id, details={"device_id": device_id, "motion": motion_detected})
    return reading
