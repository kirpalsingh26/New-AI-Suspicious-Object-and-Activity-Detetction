from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any

import numpy as np

from app.vision.types import (
    Detection,
    FaceResult,
    HandResult,
    ModelHealth,
    PoseResult,
    TrackState,
    WeaponCandidate,
)


class BaseDetector(ABC):
    @abstractmethod
    def detect(self, frame: np.ndarray) -> list[Detection]:
        ...

    @abstractmethod
    def health(self) -> ModelHealth:
        ...


class BaseTracker(ABC):
    @abstractmethod
    def update(self, frame: np.ndarray, detections: list[Detection], timestamp: float) -> list[TrackState]:
        ...

    @abstractmethod
    def health(self) -> ModelHealth:
        ...


class BasePoseEstimator(ABC):
    @abstractmethod
    def estimate(self, frame: np.ndarray, tracks: list[TrackState]) -> dict[int, PoseResult]:
        ...

    @abstractmethod
    def health(self) -> ModelHealth:
        ...


class BaseHandAnalyzer(ABC):
    @abstractmethod
    def analyze(self, frame: np.ndarray, tracks: list[TrackState], detections: list[Detection]) -> dict[int, list[HandResult]]:
        ...

    @abstractmethod
    def health(self) -> ModelHealth:
        ...


class BaseFaceAnalyzer(ABC):
    @abstractmethod
    def analyze(self, frame: np.ndarray, tracks: list[TrackState]) -> dict[int, FaceResult]:
        ...

    @abstractmethod
    def health(self) -> ModelHealth:
        ...


class BaseWeaponDetector(ABC):
    @abstractmethod
    def detect(self, frame: np.ndarray, detections: list[Detection], tracks: list[TrackState]) -> list[WeaponCandidate]:
        ...

    @abstractmethod
    def health(self) -> ModelHealth:
        ...


class BaseActionRecognizer(ABC):
    @abstractmethod
    def evaluate(self, camera_id: int, tracks: list[TrackState], timestamp: float) -> list[dict[str, Any]]:
        ...

    @abstractmethod
    def health(self) -> ModelHealth:
        ...


class BaseAnomalyDetector(ABC):
    @abstractmethod
    def score(self, camera_id: int, feature_vector: list[float]) -> float | None:
        ...

    @abstractmethod
    def health(self) -> ModelHealth:
        ...


class BaseSensorFusion(ABC):
    @abstractmethod
    def fuse(self, event: dict[str, Any], recent_readings: list[dict[str, Any]]) -> dict[str, Any]:
        ...

    @abstractmethod
    def health(self) -> ModelHealth:
        ...
