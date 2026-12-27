from __future__ import annotations

import logging
from pathlib import Path

import numpy as np

from app.core.config import config_manager, select_device
from app.vision.base import BaseDetector
from app.vision.types import Detection, ModelHealth

logger = logging.getLogger(__name__)


class YoloDetector(BaseDetector):
    """Ultralytics YOLO object detector behind the common BaseDetector interface."""

    def __init__(
        self,
        model_path: str | None = None,
        config_key: str = "models.detector",
        model_key: str = "detector",
        source_tag: str = "coco",
    ) -> None:
        self.config_key = config_key
        self.model_key = model_key
        self.source_tag = source_tag
        cfg = config_manager.get(config_key, {}) or {}
        self.confidence = float(cfg.get("confidence", 0.35))
        self.iou = float(cfg.get("iou", 0.45))
        self.imgsz = int(cfg.get("imgsz", 640))
        self.classes = cfg.get("classes")
        self.device = select_device(str(config_manager.get("system.device", "auto")))
        rel_path = model_path or str(cfg.get("path", "ml/models/yolo11n.pt"))
        self.model_path = config_manager.resolve_path(rel_path)
        self._model = None
        self._status = "unavailable"
        self._details = "Model not loaded"
        self._load()

    def _load(self) -> None:
        if not self.model_path.exists():
            self._status = "unavailable"
            self._details = f"Weights file missing: {self.model_path.name}"
            logger.warning("YoloDetector unavailable: %s", self._details)
            return
        try:
            from ultralytics import YOLO

            self._model = YOLO(str(self.model_path))
            self._status = "ready"
            self._details = f"Loaded {self.model_path.name} on {self.device}"
            logger.info("YoloDetector ready: %s", self._details)
        except Exception as exc:
            self._model = None
            self._status = "error"
            self._details = f"Failed to load detector: {exc}"
            logger.exception("YoloDetector load error")

    def reload_config(self) -> None:
        cfg = config_manager.get(self.config_key, {}) or {}
        self.confidence = float(cfg.get("confidence", 0.35))
        self.iou = float(cfg.get("iou", 0.45))
        self.imgsz = int(cfg.get("imgsz", 640))
        self.classes = cfg.get("classes")

    def detect(self, frame: np.ndarray) -> list[Detection]:
        if self._model is None or frame is None or frame.size == 0:
            return []
        try:
            results = self._model.predict(
                source=frame,
                conf=self.confidence,
                iou=self.iou,
                imgsz=self.imgsz,
                classes=self.classes,
                device=self.device,
                verbose=False,
            )
        except Exception as exc:
            # Fallback to CPU if MPS/CUDA hits an op error
            if self.device != "cpu":
                logger.warning("Detector failed on %s (%s); falling back to cpu", self.device, exc)
                self.device = "cpu"
                results = self._model.predict(
                    source=frame,
                    conf=self.confidence,
                    iou=self.iou,
                    imgsz=self.imgsz,
                    classes=self.classes,
                    device="cpu",
                    verbose=False,
                )
            else:
                logger.exception("Detector inference failed")
                return []

        detections: list[Detection] = []
        if not results:
            return detections
        res = results[0]
        names = res.names or {}
        boxes = res.boxes
        if boxes is None:
            return detections
        xyxy = boxes.xyxy.cpu().numpy()
        confs = boxes.conf.cpu().numpy()
        clss = boxes.cls.cpu().numpy().astype(int)
        for box, conf, cls_id in zip(xyxy, confs, clss):
            x1, y1, x2, y2 = float(box[0]), float(box[1]), float(box[2]), float(box[3])
            detections.append(
                Detection(
                    bbox=(x1, y1, x2, y2),
                    confidence=round(float(conf), 4),
                    class_id=int(cls_id),
                    class_name=str(names.get(int(cls_id), str(cls_id))),
                    source=self.source_tag,
                )
            )
        return detections

    def health(self) -> ModelHealth:
        return ModelHealth(
            model_key=self.model_key,
            provider="ultralytics",
            version=self.model_path.stem if self.model_path else "unknown",
            file_path=str(self.model_path),
            status=self._status,
            details=self._details,
            metrics={"device": self.device, "imgsz": self.imgsz, "confidence": self.confidence},
        )
