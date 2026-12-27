from __future__ import annotations

import logging
from typing import Any

from app.core.config import config_manager
from app.vision.base import BaseSensorFusion
from app.vision.types import ModelHealth

logger = logging.getLogger(__name__)


class SensorFusionEngine(BaseSensorFusion):
    """Fuses video events with PIR/ultrasonic sensor readings by zone and timestamp.

    Uses rule-based fusion by default, and upgrades automatically to Random Forest
    if a real trained model file exists at models.sensor_fusion.rf_model_path.
    """

    def __init__(self) -> None:
        cfg = config_manager.get("models.sensor_fusion", {}) or {}
        self.rf_path = config_manager.resolve_path(str(cfg.get("rf_model_path", "ml/models/sensor_fusion_rf.joblib")))
        self.time_window_seconds = float(cfg.get("time_window_seconds", 10.0))
        self.confidence_boost = float(cfg.get("confidence_boost", 0.20))
        self._rf_model = None
        self._provider = "rule_based"
        if self.rf_path.exists():
            try:
                import joblib

                self._rf_model = joblib.load(self.rf_path)
                self._provider = "random_forest"
                logger.info("Loaded Random Forest sensor fusion model from %s", self.rf_path)
            except Exception as exc:
                logger.warning("Failed loading RF sensor fusion model: %s", exc)

    def fuse(self, event: dict[str, Any], recent_readings: list[dict[str, Any]]) -> dict[str, Any]:
        if not recent_readings:
            return event

        motion_hits = [r for r in recent_readings if r.get("motion_detected")]
        close_ultrasonic = [
            r for r in recent_readings
            if r.get("distance_cm") is not None and float(r["distance_cm"]) < 150.0
        ]
        any_simulated = any(bool(r.get("is_simulated")) for r in recent_readings)

        if motion_hits or close_ultrasonic:
            base_conf = float(event.get("confidence", 0.5))
            if self._rf_model is not None:
                min_dist = min((float(r["distance_cm"]) for r in close_ultrasonic), default=400.0)
                features = [[base_conf, float(len(motion_hits)), min_dist, float(len(recent_readings))]]
                try:
                    fused_conf = float(self._rf_model.predict_proba(features)[0][1])
                except Exception:
                    fused_conf = min(0.99, base_conf + self.confidence_boost)
            else:
                boost = self.confidence_boost * (1.0 if motion_hits else 0.6)
                fused_conf = min(0.99, base_conf + boost)

            event["confidence"] = round(fused_conf, 3)
            expl = dict(event.get("explanation") or {})
            expl["sensor_fusion"] = {
                "provider": self._provider,
                "motion_hits": len(motion_hits),
                "close_ultrasonic_hits": len(close_ultrasonic),
                "contains_simulated_sensor": any_simulated,
                "confidence_before": round(base_conf, 3),
                "confidence_after": event["confidence"],
            }
            event["explanation"] = expl
            tag = " [SIMULATED SENSOR]" if any_simulated else " [REAL SENSOR]"
            event["summary_text"] = f"{event.get('summary_text', '')} Corroborated by {len(motion_hits)} PIR and {len(close_ultrasonic)} ultrasonic reading(s){tag}."
        return event

    def health(self) -> ModelHealth:
        return ModelHealth(
            model_key="sensor_fusion",
            provider=self._provider,
            version="rf-v1" if self._rf_model else "rule-v1",
            file_path=str(self.rf_path) if self._rf_model else None,
            status="ready",
            details=(
                "Random Forest fusion active"
                if self._rf_model
                else "Rule-based sensor fusion active (Random Forest activates when real labelled readings exist)"
            ),
        )
