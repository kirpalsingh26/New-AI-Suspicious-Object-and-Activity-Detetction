from __future__ import annotations

from datetime import datetime, timezone
from typing import Any

from sqlalchemy import (
    Boolean,
    DateTime,
    Float,
    ForeignKey,
    Integer,
    JSON,
    String,
    Text,
)
from sqlalchemy.orm import Mapped, mapped_column, relationship

from app.db.database import Base


def utcnow() -> datetime:
    return datetime.now(timezone.utc)


class User(Base):
    __tablename__ = "users"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, index=True)
    username: Mapped[str] = mapped_column(String(64), unique=True, index=True, nullable=False)
    email: Mapped[str | None] = mapped_column(String(128), unique=True, nullable=True)
    full_name: Mapped[str | None] = mapped_column(String(128), nullable=True)
    hashed_password: Mapped[str] = mapped_column(String(255), nullable=False)
    role: Mapped[str] = mapped_column(String(32), default="viewer", nullable=False)  # admin | operator | viewer
    is_active: Mapped[bool] = mapped_column(Boolean, default=True, nullable=False)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow, nullable=False)


class Camera(Base):
    __tablename__ = "cameras"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, index=True)
    name: Mapped[str] = mapped_column(String(128), nullable=False)
    source_type: Mapped[str] = mapped_column(String(32), nullable=False)  # webcam | file | rtsp
    source_uri: Mapped[str] = mapped_column(String(512), nullable=False)
    location: Mapped[str] = mapped_column(String(128), default="Unspecified", nullable=False)
    zone_group: Mapped[str] = mapped_column(String(64), default="default", nullable=False)
    detector_mode: Mapped[str] = mapped_column(String(32), default="cctv", nullable=False)  # cctv | aerial
    enabled: Mapped[bool] = mapped_column(Boolean, default=True, nullable=False)
    status: Mapped[str] = mapped_column(String(32), default="offline", nullable=False)
    fps: Mapped[float] = mapped_column(Float, default=0.0, nullable=False)
    width: Mapped[int] = mapped_column(Integer, default=0, nullable=False)
    height: Mapped[int] = mapped_column(Integer, default=0, nullable=False)
    calibration_json: Mapped[dict[str, Any] | None] = mapped_column(JSON, nullable=True)
    last_seen_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow, nullable=False)

    zones: Mapped[list["Zone"]] = relationship(back_populates="camera", cascade="all, delete-orphan")


class Zone(Base):
    __tablename__ = "zones"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, index=True)
    camera_id: Mapped[int] = mapped_column(ForeignKey("cameras.id", ondelete="CASCADE"), index=True, nullable=False)
    name: Mapped[str] = mapped_column(String(128), nullable=False)
    zone_type: Mapped[str] = mapped_column(String(32), default="restricted", nullable=False)  # restricted | monitored | entry
    polygon_json: Mapped[list[list[float]]] = mapped_column(JSON, nullable=False)  # normalized [[x,y], ...] in [0,1]
    color: Mapped[str] = mapped_column(String(16), default="#ef4444", nullable=False)
    enabled: Mapped[bool] = mapped_column(Boolean, default=True, nullable=False)
    overrides_json: Mapped[dict[str, Any] | None] = mapped_column(JSON, nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow, nullable=False)

    camera: Mapped["Camera"] = relationship(back_populates="zones")
    schedules: Mapped[list["Schedule"]] = relationship(back_populates="zone", cascade="all, delete-orphan")


class Schedule(Base):
    __tablename__ = "schedules"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, index=True)
    zone_id: Mapped[int] = mapped_column(ForeignKey("zones.id", ondelete="CASCADE"), index=True, nullable=False)
    name: Mapped[str] = mapped_column(String(128), default="Default Schedule", nullable=False)
    days_of_week: Mapped[list[int]] = mapped_column(JSON, default=lambda: [0, 1, 2, 3, 4, 5, 6], nullable=False)  # 0=Mon..6=Sun
    start_time: Mapped[str] = mapped_column(String(8), default="00:00", nullable=False)  # HH:MM
    end_time: Mapped[str] = mapped_column(String(8), default="23:59", nullable=False)  # HH:MM
    enabled: Mapped[bool] = mapped_column(Boolean, default=True, nullable=False)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow, nullable=False)

    zone: Mapped["Zone"] = relationship(back_populates="schedules")


class Sensor(Base):
    __tablename__ = "sensors"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, index=True)
    device_id: Mapped[str] = mapped_column(String(64), unique=True, index=True, nullable=False)
    name: Mapped[str] = mapped_column(String(128), nullable=False)
    sensor_type: Mapped[str] = mapped_column(String(32), default="multi", nullable=False)  # pir | ultrasonic | multi
    camera_id: Mapped[int | None] = mapped_column(ForeignKey("cameras.id", ondelete="SET NULL"), nullable=True)
    zone_name: Mapped[str] = mapped_column(String(64), default="default", nullable=False)
    location: Mapped[str] = mapped_column(String(128), default="Unspecified", nullable=False)
    is_simulated: Mapped[bool] = mapped_column(Boolean, default=False, nullable=False)
    status: Mapped[str] = mapped_column(String(32), default="offline", nullable=False)
    last_seen_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    metadata_json: Mapped[dict[str, Any] | None] = mapped_column(JSON, nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow, nullable=False)


class SensorReading(Base):
    __tablename__ = "sensor_readings"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, index=True)
    sensor_id: Mapped[int] = mapped_column(ForeignKey("sensors.id", ondelete="CASCADE"), index=True, nullable=False)
    camera_id: Mapped[int | None] = mapped_column(Integer, index=True, nullable=True)
    zone_name: Mapped[str] = mapped_column(String(64), default="default", index=True, nullable=False)
    motion_detected: Mapped[bool] = mapped_column(Boolean, default=False, nullable=False)
    distance_cm: Mapped[float | None] = mapped_column(Float, nullable=True)
    value_json: Mapped[dict[str, Any] | None] = mapped_column(JSON, nullable=True)
    is_simulated: Mapped[bool] = mapped_column(Boolean, default=False, nullable=False)
    timestamp: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow, index=True, nullable=False)


class TrackRecord(Base):
    __tablename__ = "tracks"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, index=True)
    camera_id: Mapped[int] = mapped_column(ForeignKey("cameras.id", ondelete="CASCADE"), index=True, nullable=False)
    track_id: Mapped[int] = mapped_column(Integer, index=True, nullable=False)
    class_name: Mapped[str] = mapped_column(String(64), nullable=False)
    first_seen: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow, nullable=False)
    last_seen: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow, nullable=False)
    max_speed: Mapped[float] = mapped_column(Float, default=0.0, nullable=False)
    last_activity: Mapped[str | None] = mapped_column(String(64), nullable=True)
    trajectory_json: Mapped[list[list[float]] | None] = mapped_column(JSON, nullable=True)
    summary_json: Mapped[dict[str, Any] | None] = mapped_column(JSON, nullable=True)


class EventRecord(Base):
    __tablename__ = "events"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, index=True)
    camera_id: Mapped[int] = mapped_column(ForeignKey("cameras.id", ondelete="CASCADE"), index=True, nullable=False)
    zone_id: Mapped[int | None] = mapped_column(ForeignKey("zones.id", ondelete="SET NULL"), nullable=True)
    event_type: Mapped[str] = mapped_column(String(64), index=True, nullable=False)
    label: Mapped[str] = mapped_column(String(128), nullable=False)
    severity: Mapped[str] = mapped_column(String(16), index=True, nullable=False)  # low | medium | high | critical
    confidence: Mapped[float] = mapped_column(Float, default=0.0, nullable=False)
    track_ids_json: Mapped[list[int] | None] = mapped_column(JSON, nullable=True)
    explanation_json: Mapped[dict[str, Any]] = mapped_column(JSON, default=dict, nullable=False)
    summary_text: Mapped[str] = mapped_column(Text, default="", nullable=False)
    is_uncertain: Mapped[bool] = mapped_column(Boolean, default=False, nullable=False)
    correlation_group_id: Mapped[str | None] = mapped_column(String(64), index=True, nullable=True)
    start_time: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow, index=True, nullable=False)
    end_time: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow, nullable=False)


class Alert(Base):
    __tablename__ = "alerts"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, index=True)
    event_id: Mapped[int] = mapped_column(ForeignKey("events.id", ondelete="CASCADE"), index=True, nullable=False)
    camera_id: Mapped[int] = mapped_column(ForeignKey("cameras.id", ondelete="CASCADE"), index=True, nullable=False)
    severity: Mapped[str] = mapped_column(String(16), index=True, nullable=False)
    title: Mapped[str] = mapped_column(String(200), nullable=False)
    message: Mapped[str] = mapped_column(Text, default="", nullable=False)
    status: Mapped[str] = mapped_column(String(32), default="open", index=True, nullable=False)
    # open | acknowledged | verified | false_alarm | unresolved
    cooldown_key: Mapped[str | None] = mapped_column(String(128), index=True, nullable=True)
    acknowledged_by: Mapped[int | None] = mapped_column(ForeignKey("users.id", ondelete="SET NULL"), nullable=True)
    acknowledged_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    ai_verdict: Mapped[str | None] = mapped_column(String(32), nullable=True)
    ai_disagreement: Mapped[bool] = mapped_column(Boolean, default=False, nullable=False)
    ai_review_json: Mapped[dict[str, Any] | None] = mapped_column(JSON, nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow, index=True, nullable=False)
    updated_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow, onupdate=utcnow, nullable=False)

    event: Mapped["EventRecord"] = relationship()
    evidence: Mapped[list["Evidence"]] = relationship(back_populates="alert", cascade="all, delete-orphan")
    reviews: Mapped[list["Review"]] = relationship(back_populates="alert", cascade="all, delete-orphan")


class Evidence(Base):
    __tablename__ = "evidence"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, index=True)
    alert_id: Mapped[int] = mapped_column(ForeignKey("alerts.id", ondelete="CASCADE"), index=True, nullable=False)
    event_id: Mapped[int] = mapped_column(ForeignKey("events.id", ondelete="CASCADE"), index=True, nullable=False)
    snapshot_path: Mapped[str | None] = mapped_column(String(512), nullable=True)
    clip_path: Mapped[str | None] = mapped_column(String(512), nullable=True)
    clip_status: Mapped[str] = mapped_column(String(32), default="pending", nullable=False)  # pending | ready | unavailable
    metadata_json: Mapped[dict[str, Any] | None] = mapped_column(JSON, nullable=True)
    sensor_snapshot_json: Mapped[list[dict[str, Any]] | None] = mapped_column(JSON, nullable=True)
    sha256_hash: Mapped[str | None] = mapped_column(String(64), nullable=True)
    expires_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow, nullable=False)

    alert: Mapped["Alert"] = relationship(back_populates="evidence")


class Review(Base):
    __tablename__ = "reviews"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, index=True)
    alert_id: Mapped[int] = mapped_column(ForeignKey("alerts.id", ondelete="CASCADE"), index=True, nullable=False)
    user_id: Mapped[int | None] = mapped_column(ForeignKey("users.id", ondelete="SET NULL"), nullable=True)
    username: Mapped[str] = mapped_column(String(64), default="unknown", nullable=False)
    decision: Mapped[str] = mapped_column(String(32), nullable=False)  # verified | false_alarm | unresolved
    notes: Mapped[str] = mapped_column(Text, default="", nullable=False)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow, nullable=False)

    alert: Mapped["Alert"] = relationship(back_populates="reviews")


class ModelVersion(Base):
    __tablename__ = "model_versions"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, index=True)
    model_key: Mapped[str] = mapped_column(String(64), unique=True, index=True, nullable=False)
    provider: Mapped[str] = mapped_column(String(64), nullable=False)
    version: Mapped[str] = mapped_column(String(64), default="pretrained", nullable=False)
    file_path: Mapped[str | None] = mapped_column(String(512), nullable=True)
    status: Mapped[str] = mapped_column(String(32), default="unavailable", nullable=False)  # ready | proxy | unavailable | error
    details: Mapped[str] = mapped_column(Text, default="", nullable=False)
    metrics_json: Mapped[dict[str, Any] | None] = mapped_column(JSON, nullable=True)
    is_active: Mapped[bool] = mapped_column(Boolean, default=True, nullable=False)
    updated_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow, onupdate=utcnow, nullable=False)


class AuditLog(Base):
    __tablename__ = "audit_logs"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, index=True)
    user_id: Mapped[int | None] = mapped_column(Integer, nullable=True)
    username: Mapped[str] = mapped_column(String(64), default="system", nullable=False)
    action: Mapped[str] = mapped_column(String(128), index=True, nullable=False)
    resource_type: Mapped[str] = mapped_column(String(64), default="system", nullable=False)
    resource_id: Mapped[str | None] = mapped_column(String(64), nullable=True)
    details_json: Mapped[dict[str, Any] | None] = mapped_column(JSON, nullable=True)
    ip_address: Mapped[str | None] = mapped_column(String(64), nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow, index=True, nullable=False)


class GeminiUsage(Base):
    """Persistent daily Gemini API call counter & backoff state shared across all Gemini features."""

    __tablename__ = "gemini_usage"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, index=True)
    usage_date: Mapped[str] = mapped_column(String(16), unique=True, index=True, nullable=False)
    call_count: Mapped[int] = mapped_column(Integer, default=0, nullable=False)
    daily_exhausted: Mapped[bool] = mapped_column(Boolean, default=False, nullable=False)
    retry_not_before_ts: Mapped[float] = mapped_column(Float, default=0.0, nullable=False)
    updated_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow, onupdate=utcnow, nullable=False)


class GeminiRequestLog(Base):
    """Audit log for every Gemini API call attempt (never stores the API key)."""

    __tablename__ = "gemini_request_logs"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, index=True)
    usage_date: Mapped[str] = mapped_column(String(16), index=True, nullable=False)
    epoch_s: Mapped[float] = mapped_column(Float, index=True, nullable=False)
    purpose: Mapped[str] = mapped_column(String(64), index=True, nullable=False)
    model: Mapped[str] = mapped_column(String(64), nullable=False)
    status: Mapped[str] = mapped_column(String(64), index=True, nullable=False)
    http_status: Mapped[int | None] = mapped_column(Integer, nullable=True)
    prompt_tokens: Mapped[int | None] = mapped_column(Integer, nullable=True)
    output_tokens: Mapped[int | None] = mapped_column(Integer, nullable=True)
    total_tokens: Mapped[int | None] = mapped_column(Integer, nullable=True)
    latency_ms: Mapped[float | None] = mapped_column(Float, nullable=True)
    retry_after_s: Mapped[float | None] = mapped_column(Float, nullable=True)
    job_id: Mapped[str | None] = mapped_column(String(64), nullable=True)
    note: Mapped[str] = mapped_column(Text, default="", nullable=False)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow, index=True, nullable=False)


class DeepAnalysisCache(Base):
    """Cached text-only Deep Analysis results keyed by uploaded video SHA-256 (zero saved images)."""

    __tablename__ = "deep_analysis_cache"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, index=True)
    file_sha256: Mapped[str] = mapped_column(String(64), unique=True, index=True, nullable=False)
    job_id: Mapped[str] = mapped_column(String(32), nullable=False)
    total_frames: Mapped[int] = mapped_column(Integer, default=0, nullable=False)
    gemini_status: Mapped[str] = mapped_column(String(128), default="unavailable", nullable=False)
    gemini_summary: Mapped[str | None] = mapped_column(Text, nullable=True)
    result_json: Mapped[dict[str, Any]] = mapped_column(JSON, default=dict, nullable=False)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow, nullable=False)


class TrainerSample(Base):
    """User-uploaded video or image for Model Trainer review, memory, and dataset building."""

    __tablename__ = "trainer_samples"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, index=True)
    filename: Mapped[str] = mapped_column(String(255), nullable=False)
    file_path: Mapped[str] = mapped_column(String(512), nullable=False)
    file_sha256: Mapped[str] = mapped_column(String(64), index=True, nullable=False)
    media_type: Mapped[str] = mapped_column(String(16), nullable=False)  # video | image
    task_type: Mapped[str] = mapped_column(String(16), default="weapon", nullable=False)  # weapon | action | negative
    primary_label: Mapped[str] = mapped_column(String(64), default="normal", nullable=False)
    description: Mapped[str] = mapped_column(Text, default="", nullable=False)
    time_ranges_json: Mapped[list[dict[str, Any]]] = mapped_column(JSON, default=list, nullable=False)
    duration_s: Mapped[float] = mapped_column(Float, default=0.0, nullable=False)
    fps: Mapped[float] = mapped_column(Float, default=0.0, nullable=False)
    total_video_frames: Mapped[int] = mapped_column(Integer, default=0, nullable=False)
    width: Mapped[int] = mapped_column(Integer, default=0, nullable=False)
    height: Mapped[int] = mapped_column(Integer, default=0, nullable=False)
    is_negative: Mapped[bool] = mapped_column(Boolean, default=False, nullable=False)
    status: Mapped[str] = mapped_column(String(32), default="uploaded", nullable=False)
    # uploaded | suggested | approved
    created_by: Mapped[str] = mapped_column(String(64), default="admin", nullable=False)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow, nullable=False)

    annotations: Mapped[list["TrainerFrameAnnotation"]] = relationship(
        back_populates="sample", cascade="all, delete-orphan"
    )


class TrainerFrameAnnotation(Base):
    """Per-frame boxes & labels. Only approved=True rows are used in Instant Memory or Real Training."""

    __tablename__ = "trainer_frame_annotations"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, index=True)
    sample_id: Mapped[int] = mapped_column(ForeignKey("trainer_samples.id", ondelete="CASCADE"), index=True, nullable=False)
    file_sha256: Mapped[str] = mapped_column(String(64), default="", index=True, nullable=False)
    frame_idx: Mapped[int] = mapped_column(Integer, default=0, index=True, nullable=False)
    time_s: Mapped[float] = mapped_column(Float, default=0.0, nullable=False)
    image_path: Mapped[str] = mapped_column(String(512), nullable=False)
    label: Mapped[str] = mapped_column(String(64), default="normal", nullable=False)
    labels_json: Mapped[list[str]] = mapped_column(JSON, default=list, nullable=False)
    note: Mapped[str] = mapped_column(Text, default="", nullable=False)
    fingerprint_json: Mapped[dict[str, Any] | None] = mapped_column(JSON, nullable=True)
    is_negative: Mapped[bool] = mapped_column(Boolean, default=False, nullable=False)
    suggested_boxes_json: Mapped[list[dict[str, Any]]] = mapped_column(JSON, default=list, nullable=False)
    approved_boxes_json: Mapped[list[dict[str, Any]]] = mapped_column(JSON, default=list, nullable=False)
    features_json: Mapped[dict[str, Any]] = mapped_column(JSON, default=dict, nullable=False)
    gemini_note: Mapped[str] = mapped_column(Text, default="", nullable=False)
    suggestion_source: Mapped[str] = mapped_column(String(64), default="local", nullable=False)
    approval_status: Mapped[str] = mapped_column(String(32), default="pending_review", index=True, nullable=False)
    # pending_review | approved | rejected
    approved: Mapped[bool] = mapped_column(Boolean, default=False, index=True, nullable=False)
    approved_by: Mapped[str | None] = mapped_column(String(64), nullable=True)
    approved_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    include_in_memory: Mapped[bool] = mapped_column(Boolean, default=True, nullable=False)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow, nullable=False)

    sample: Mapped["TrainerSample"] = relationship(back_populates="annotations")


class TrainerModelVersion(Base):
    """Versioned trained models with real unseen evaluation metrics, comparison, activation, and rollback."""

    __tablename__ = "trainer_model_versions"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, index=True)
    task_type: Mapped[str] = mapped_column(String(16), index=True, nullable=False)  # weapon | action
    version_tag: Mapped[str] = mapped_column(String(64), unique=True, index=True, nullable=False)
    file_path: Mapped[str] = mapped_column(String(512), nullable=False)
    base_model: Mapped[str] = mapped_column(String(128), default="", nullable=False)
    dataset_version: Mapped[str] = mapped_column(String(64), default="", nullable=False)
    status: Mapped[str] = mapped_column(String(32), default="trained", nullable=False)
    # trained | active | archived | failed
    metrics_json: Mapped[dict[str, Any]] = mapped_column(JSON, default=dict, nullable=False)
    comparison_json: Mapped[dict[str, Any] | None] = mapped_column(JSON, nullable=True)
    classes_json: Mapped[list[str]] = mapped_column(JSON, default=list, nullable=False)
    split_summary_json: Mapped[dict[str, Any]] = mapped_column(JSON, default=dict, nullable=False)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow, nullable=False)
    activated_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)


class TrainerFillBatch(Base):
    """Stores one atomic 'fill between frames' operation so it can be cleanly undone."""

    __tablename__ = "trainer_fill_batches"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, index=True)
    sample_id: Mapped[int] = mapped_column(ForeignKey("trainer_samples.id", ondelete="CASCADE"), index=True, nullable=False)
    source_start_frame: Mapped[int] = mapped_column(Integer, nullable=False)
    source_end_frame: Mapped[int] = mapped_column(Integer, nullable=False)
    start_frame: Mapped[int] = mapped_column(Integer, nullable=False)
    end_frame: Mapped[int] = mapped_column(Integer, nullable=False)
    labels_json: Mapped[list[str]] = mapped_column(JSON, default=list, nullable=False)
    created_frame_ids_json: Mapped[list[int]] = mapped_column(JSON, default=list, nullable=False)
    previous_snapshots_json: Mapped[list[dict[str, Any]]] = mapped_column(JSON, default=list, nullable=False)
    undone: Mapped[bool] = mapped_column(Boolean, default=False, index=True, nullable=False)
    created_by: Mapped[str] = mapped_column(String(64), default="admin", nullable=False)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow, nullable=False)
