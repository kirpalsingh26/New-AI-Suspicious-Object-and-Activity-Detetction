from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np


@dataclass
class FramePacket:
    camera_id: int
    frame: np.ndarray
    timestamp: float  # epoch seconds
    frame_index: int
    fps: float = 0.0
    width: int = 0
    height: int = 0
    media_time_s: float | None = None
    is_replay: bool = False
    seek_epoch: int = 0


@dataclass
class Detection:
    bbox: tuple[float, float, float, float]  # x1, y1, x2, y2 in pixels
    confidence: float
    class_id: int
    class_name: str
    track_id: int | None = None
    source: str = "coco"  # coco | weapon_custom


@dataclass
class PoseResult:
    track_id: int
    keypoints: list[tuple[float, float, float]]  # (x, y, conf) x 17 COCO keypoints
    torso_angle_deg: float | None = None
    aspect_ratio: float = 0.0  # w / h


@dataclass
class HandResult:
    track_id: int
    handedness: str  # Left | Right | unknown
    landmarks: list[tuple[float, float]]  # normalized or pixel (x, y) x 21
    wrist_px: tuple[float, float]
    raised: bool = False
    nearby_objects: list[str] = field(default_factory=list)


@dataclass
class FaceResult:
    track_id: int
    visible: bool
    bbox: tuple[float, float, float, float] | None = None
    head_direction: str = "not visible"  # forward | left | right | up | down | not visible
    covered: bool = False
    status: str = "not visible"  # visible | covered | not visible
    reason: str = ""


@dataclass
class WeaponCandidate:
    bbox: tuple[float, float, float, float]
    class_name: str
    group_type: str  # firearm | sharp | blunt
    length_class: str  # short | long
    confidence: float
    object_id: int | None = None
    object_key: str | None = None
    linked_track_id: int | None = None
    linked_hand: str | None = None
    source_model: str = "coco_proxy"  # custom | coco_proxy
    consecutive_hits: int = 0
    window_size: int = 12
    class_scores: dict[str, float] = field(default_factory=dict)
    review_required: bool = False


@dataclass
class TrackState:
    track_id: int
    class_name: str
    bbox: tuple[float, float, float, float]
    confidence: float
    foot_point: tuple[float, float]  # bottom center (x, y)
    center: tuple[float, float]
    height_px: float
    first_seen: float
    last_seen: float
    speed_hps: float = 0.0  # person heights per second (or calibrated m/s)
    speed_calibrated_mps: float | None = None
    direction_deg: float = 0.0
    activity: str = "standing"
    trajectory: list[tuple[float, float, float]] = field(default_factory=list)  # (x, y, t)
    pose: PoseResult | None = None
    hands: list[HandResult] = field(default_factory=list)
    face: FaceResult | None = None
    in_zones: list[int] = field(default_factory=list)
    entry_direction: str | None = None


@dataclass
class FrameAnalysis:
    camera_id: int
    timestamp: float
    frame_index: int
    width: int
    height: int
    fps: float
    inference_ms: float
    detections: list[Detection] = field(default_factory=list)
    tracks: list[TrackState] = field(default_factory=list)
    weapons: list[WeaponCandidate] = field(default_factory=list)
    raw_weapon_candidates: list[dict[str, Any]] = field(default_factory=list)
    crowd_count: int = 0
    mean_speed: float = 0.0
    anomaly_score: float | None = None
    events: list[dict[str, Any]] = field(default_factory=list)


@dataclass
class ModelHealth:
    model_key: str
    provider: str
    version: str
    file_path: str | None
    status: str  # ready | proxy | unavailable | error
    details: str
    metrics: dict[str, Any] = field(default_factory=dict)
