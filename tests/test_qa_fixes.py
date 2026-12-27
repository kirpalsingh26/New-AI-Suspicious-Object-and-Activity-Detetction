from __future__ import annotations

import threading
from types import SimpleNamespace

from fastapi.testclient import TestClient

from app.api.routes_cameras import camera_mjpeg_stream
from app.core.config import env_settings
from app.events.alerts.manager import AlertManager
from app.events.evidence.manager import EvidenceManager
from app.events.fusion.engine import SensorFusionEngine
from app.db.database import SessionLocal
from app.db.models import Alert, Camera, EventRecord, Sensor
from app.main import app
from app.services.pipeline import pipeline_manager
from app.vision.sources.capture import VideoSourceWorker


def test_mjpeg_stream_exits_when_pipeline_stopped():
    import asyncio

    stop_evt = threading.Event()
    stop_evt.set()
    fake_pipe = SimpleNamespace(_stop=stop_evt, render_frame_jpeg=lambda *a, **k: b"jpg")
    old = pipeline_manager.pipelines.get(9999)
    pipeline_manager.pipelines[9999] = fake_pipe
    try:
        resp = camera_mjpeg_stream(9999, _=None)

        async def _collect():
            return [chunk async for chunk in resp.body_iterator]

        assert asyncio.run(_collect()) == []
    finally:
        if old is None:
            pipeline_manager.pipelines.pop(9999, None)
        else:
            pipeline_manager.pipelines[9999] = old
