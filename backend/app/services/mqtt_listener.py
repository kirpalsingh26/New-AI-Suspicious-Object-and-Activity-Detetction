from __future__ import annotations

import json
import logging
from datetime import datetime, timezone

from app.db.database import SessionLocal
from app.db.models import Sensor, SensorReading
from app.services.pipeline import pipeline_manager

logger = logging.getLogger(__name__)


def _is_test_or_simulated_device(device_id: str) -> bool:
    normalized = (device_id or "").strip().lower()
    return "test" in normalized or normalized.startswith("sim")


class MQTTIngestor:
    """Optional MQTT listener for ESP32 devices publishing JSON to surveillance/sensors/+."""

    def __init__(self, broker_host: str = "localhost", broker_port: int = 1883, topic: str = "surveillance/sensors/#") -> None:
        self.broker_host = broker_host
        self.broker_port = broker_port
        self.topic = topic
        self._client = None
        self.connected = False

    def start(self) -> bool:
        try:
            import paho.mqtt.client as mqtt

            client = mqtt.Client(mqtt.CallbackAPIVersion.VERSION2)

            def on_connect(_c, _u, _f, rc, _p=None):
                self.connected = (rc == 0)
                if self.connected:
                    _c.subscribe(self.topic)
                    logger.info("MQTT subscribed to %s", self.topic)

            def on_message(_c, _u, msg):
                try:
                    data = json.loads(msg.payload.decode("utf-8"))
                    device_id = str(data.get("device_id", "esp32-mqtt"))
                    db = SessionLocal()
                    try:
                        sensor = db.query(Sensor).filter(Sensor.device_id == device_id).first()
                        is_test_or_simulated = _is_test_or_simulated_device(device_id) or bool(data.get("is_simulated", False))
                        if not sensor:
                            sensor = Sensor(
                                device_id=device_id,
                                name=f"ESP32 {device_id}",
                                sensor_type="multi",
                                zone_name=str(data.get("zone_name", "default")),
                                is_simulated=is_test_or_simulated,
                                status="online",
                            )
                            db.add(sensor)
                            db.commit()
                            db.refresh(sensor)
                        sensor.status = "online"
                        if is_test_or_simulated:
                            sensor.is_simulated = True
                        sensor.last_seen_at = datetime.now(timezone.utc)
                        reading = SensorReading(
                            sensor_id=sensor.id,
                            camera_id=sensor.camera_id,
                            zone_name=str(data.get("zone_name") or sensor.zone_name),
                            motion_detected=bool(data.get("motion_detected", False)),
                            distance_cm=data.get("distance_cm"),
                            value_json=data,
                            is_simulated=is_test_or_simulated,
                        )
                        db.add(reading)
                        db.commit()
                        pipeline_manager.ws_hub.broadcast(
                            "sensor",
                            {
                                "device_id": device_id,
                                "zone_name": reading.zone_name,
                                "motion_detected": reading.motion_detected,
                                "distance_cm": reading.distance_cm,
                                "is_simulated": reading.is_simulated,
                                "timestamp": reading.timestamp.isoformat(),
                            },
                        )
                    finally:
                        db.close()
                except Exception as exc:
                    logger.warning("Invalid MQTT payload: %s", exc)

            client.on_connect = on_connect
            client.on_message = on_message
            client.connect_async(self.broker_host, self.broker_port, keepalive=30)
            client.loop_start()
            self._client = client
            return True
        except Exception as exc:
            logger.info("MQTT broker unavailable (%s); HTTP ingest remains active", exc)
            return False

    def stop(self) -> None:
        if self._client:
            self._client.loop_stop()
            self._client.disconnect()
