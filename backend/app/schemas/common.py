from __future__ import annotations

from datetime import datetime
from typing import Any

from pydantic import BaseModel, Field


class TokenResponse(BaseModel):
    access_token: str
    token_type: str = "bearer"
    user: "UserOut"


class LoginRequest(BaseModel):
    username: str = Field(min_length=1, max_length=64)
    password: str = Field(min_length=1, max_length=128)


class UserOut(BaseModel):
    id: int
    username: str
    email: str | None = None
    full_name: str | None = None
    role: str
    is_active: bool
    created_at: datetime

    model_config = {"from_attributes": True}


class UserCreate(BaseModel):
    username: str = Field(min_length=3, max_length=64)
    password: str = Field(min_length=6, max_length=128)
    email: str | None = None
    full_name: str | None = None
    role: str = Field(default="viewer", pattern="^(admin|operator|viewer)$")


class CameraCreate(BaseModel):
    name: str = Field(min_length=1, max_length=128)
    source_type: str = Field(pattern="^(webcam|file|rtsp)$")
    source_uri: str = Field(min_length=1, max_length=512)
    location: str = Field(default="Unspecified", max_length=128)
    zone_group: str = Field(default="default", max_length=64)
    detector_mode: str = Field(default="cctv", pattern="^(cctv|aerial)$")
    enabled: bool = True
    calibration_json: dict[str, Any] | None = None


class CameraUpdate(BaseModel):
    name: str | None = Field(default=None, min_length=1, max_length=128)
    source_type: str | None = Field(default=None, pattern="^(webcam|file|rtsp)$")
    source_uri: str | None = Field(default=None, min_length=1, max_length=512)
    location: str | None = None
    zone_group: str | None = None
    detector_mode: str | None = Field(default=None, pattern="^(cctv|aerial)$")
    enabled: bool | None = None
    calibration_json: dict[str, Any] | None = None


class CameraOut(BaseModel):
    id: int
    name: str
    source_type: str
    source_uri: str
    location: str
    zone_group: str
    detector_mode: str = "cctv"
    enabled: bool
    status: str
    fps: float
    width: int
    height: int
    calibration_json: dict[str, Any] | None = None
    last_seen_at: datetime | None = None
    created_at: datetime

    model_config = {"from_attributes": True}


class ScheduleCreate(BaseModel):
    name: str = Field(default="Default Schedule", max_length=128)
    days_of_week: list[int] = Field(default_factory=lambda: [0, 1, 2, 3, 4, 5, 6])
    start_time: str = Field(default="00:00", pattern=r"^\d{2}:\d{2}$")
    end_time: str = Field(default="23:59", pattern=r"^\d{2}:\d{2}$")
    enabled: bool = True


class ScheduleOut(ScheduleCreate):
    id: int
    zone_id: int
    created_at: datetime

    model_config = {"from_attributes": True}


class ZoneCreate(BaseModel):
    camera_id: int
    name: str = Field(min_length=1, max_length=128)
    zone_type: str = Field(default="restricted", pattern="^(restricted|monitored|entry)$")
    polygon_json: list[list[float]] = Field(min_length=3)
    color: str = Field(default="#ef4444", max_length=16)
    enabled: bool = True
    overrides_json: dict[str, Any] | None = None


class ZoneUpdate(BaseModel):
    name: str | None = None
    zone_type: str | None = Field(default=None, pattern="^(restricted|monitored|entry)$")
    polygon_json: list[list[float]] | None = None
    color: str | None = None
    enabled: bool | None = None
    overrides_json: dict[str, Any] | None = None


class ZoneOut(BaseModel):
    id: int
    camera_id: int
    name: str
    zone_type: str
    polygon_json: list[list[float]]
    color: str
    enabled: bool
    overrides_json: dict[str, Any] | None = None
    created_at: datetime
    schedules: list[ScheduleOut] = []

    model_config = {"from_attributes": True}


class SensorCreate(BaseModel):
    device_id: str = Field(min_length=1, max_length=64)
    name: str = Field(min_length=1, max_length=128)
    sensor_type: str = Field(default="multi", pattern="^(pir|ultrasonic|buzzer|led|multi)$")
    camera_id: int | None = None
    zone_name: str = Field(default="default", max_length=64)
    location: str = Field(default="Unspecified", max_length=128)
    is_simulated: bool = False


class SensorOut(BaseModel):
    id: int
    device_id: str
    name: str
    sensor_type: str
    camera_id: int | None = None
    zone_name: str
    location: str
    is_simulated: bool
    status: str
    last_seen_at: datetime | None = None
    metadata_json: dict[str, Any] | None = None
    created_at: datetime

    model_config = {"from_attributes": True}


class SensorReadingIn(BaseModel):
    device_id: str = Field(min_length=1, max_length=64)
    zone_name: str | None = None
    camera_id: int | None = None
    motion_detected: bool = False
    distance_cm: float | None = Field(default=None, ge=0.0, le=1000.0)
    value_json: dict[str, Any] | None = None
    is_simulated: bool = False


class SensorReadingOut(BaseModel):
    id: int
    sensor_id: int
    camera_id: int | None = None
    zone_name: str
    motion_detected: bool
    distance_cm: float | None = None
    value_json: dict[str, Any] | None = None
    is_simulated: bool
    timestamp: datetime

    model_config = {"from_attributes": True}


class ReviewCreate(BaseModel):
    decision: str = Field(pattern="^(verified|false_alarm|unresolved)$")
    notes: str = Field(default="", max_length=1000)


class ReviewOut(BaseModel):
    id: int
    alert_id: int
    user_id: int | None = None
    username: str
    decision: str
    notes: str
    created_at: datetime

    model_config = {"from_attributes": True}


class EvidenceOut(BaseModel):
    id: int
    alert_id: int
    event_id: int
    snapshot_path: str | None = None
    clip_path: str | None = None
    clip_status: str
    metadata_json: dict[str, Any] | None = None
    sensor_snapshot_json: list[dict[str, Any]] | None = None
    sha256_hash: str | None = None
    expires_at: datetime | None = None
    created_at: datetime

    model_config = {"from_attributes": True}


class EventOut(BaseModel):
    id: int
    camera_id: int
    zone_id: int | None = None
    event_type: str
    label: str
    severity: str
    confidence: float
    track_ids_json: list[int] | None = None
    explanation_json: dict[str, Any]
    summary_text: str
    is_uncertain: bool
    correlation_group_id: str | None = None
    start_time: datetime
    end_time: datetime | None = None
    created_at: datetime

    model_config = {"from_attributes": True}


class AlertOut(BaseModel):
    id: int
    event_id: int
    camera_id: int
    severity: str
    title: str
    message: str
    status: str
    cooldown_key: str | None = None
    acknowledged_by: int | None = None
    acknowledged_at: datetime | None = None
    ai_verdict: str | None = None
    ai_disagreement: bool = False
    ai_review_json: dict[str, Any] | None = None
    camera_source_type: str | None = None
    created_at: datetime
    updated_at: datetime
    event: EventOut
    evidence: list[EvidenceOut] = []
    reviews: list[ReviewOut] = []

    model_config = {"from_attributes": True}


class ModelStatusOut(BaseModel):
    model_key: str
    provider: str
    version: str
    file_path: str | None = None
    status: str
    details: str
    metrics_json: dict[str, Any] | None = None
    updated_at: datetime | None = None


class AuditLogOut(BaseModel):
    id: int
    user_id: int | None = None
    username: str
    action: str
    resource_type: str
    resource_id: str | None = None
    details_json: dict[str, Any] | None = None
    ip_address: str | None = None
    created_at: datetime

    model_config = {"from_attributes": True}


class ConfigPatch(BaseModel):
    patch: dict[str, Any]
