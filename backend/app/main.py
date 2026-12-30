from __future__ import annotations

import asyncio
import logging
from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from app.api import routes_auth, routes_cameras, routes_incidents, routes_reports, routes_sensors, routes_system, routes_trainer, routes_zones
from app.core.config import env_settings
from app.db.database import Base, SessionLocal, engine
from app.db.seed import seed_default_camera, seed_default_users
from app.services.mqtt_listener import MQTTIngestor
from app.services.pipeline import pipeline_manager

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)-7s | %(name)s | %(message)s",
)
logger = logging.getLogger(__name__)

mqtt_ingestor = MQTTIngestor()


@asynccontextmanager
async def lifespan(_app: FastAPI):
    Base.metadata.create_all(bind=engine)
    # Safe lightweight migration for existing SQLite DBs missing detector_mode
    with engine.connect() as conn:
        cols = [row[1] for row in conn.exec_driver_sql("PRAGMA table_info(cameras)").fetchall()]
        if "detector_mode" not in cols:
            conn.exec_driver_sql("ALTER TABLE cameras ADD COLUMN detector_mode VARCHAR(32) NOT NULL DEFAULT 'cctv'")
        acols = [row[1] for row in conn.exec_driver_sql("PRAGMA table_info(alerts)").fetchall()]
        if "ai_verdict" not in acols:
            conn.exec_driver_sql("ALTER TABLE alerts ADD COLUMN ai_verdict VARCHAR(32)")
        if "ai_disagreement" not in acols:
            conn.exec_driver_sql("ALTER TABLE alerts ADD COLUMN ai_disagreement BOOLEAN NOT NULL DEFAULT 0")
        if "ai_review_json" not in acols:
            conn.exec_driver_sql("ALTER TABLE alerts ADD COLUMN ai_review_json JSON")
        gcols = [row[1] for row in conn.exec_driver_sql("PRAGMA table_info(gemini_usage)").fetchall()]
        if gcols:
            if "daily_exhausted" not in gcols:
                conn.exec_driver_sql("ALTER TABLE gemini_usage ADD COLUMN daily_exhausted BOOLEAN NOT NULL DEFAULT 0")
            if "retry_not_before_ts" not in gcols:
                conn.exec_driver_sql("ALTER TABLE gemini_usage ADD COLUMN retry_not_before_ts FLOAT NOT NULL DEFAULT 0")
        tscols = [row[1] for row in conn.exec_driver_sql("PRAGMA table_info(trainer_samples)").fetchall()]
        if tscols:
            if "fps" not in tscols:
                conn.exec_driver_sql("ALTER TABLE trainer_samples ADD COLUMN fps FLOAT NOT NULL DEFAULT 0")
            if "total_video_frames" not in tscols:
                conn.exec_driver_sql("ALTER TABLE trainer_samples ADD COLUMN total_video_frames INTEGER NOT NULL DEFAULT 0")
        tfcols = [row[1] for row in conn.exec_driver_sql("PRAGMA table_info(trainer_frame_annotations)").fetchall()]
        if tfcols:
            if "file_sha256" not in tfcols:
                conn.exec_driver_sql("ALTER TABLE trainer_frame_annotations ADD COLUMN file_sha256 VARCHAR(64) NOT NULL DEFAULT ''")
            if "labels_json" not in tfcols:
                conn.exec_driver_sql("ALTER TABLE trainer_frame_annotations ADD COLUMN labels_json JSON NOT NULL DEFAULT '[]'")
            if "note" not in tfcols:
                conn.exec_driver_sql("ALTER TABLE trainer_frame_annotations ADD COLUMN note TEXT NOT NULL DEFAULT ''")
            if "fingerprint_json" not in tfcols:
                conn.exec_driver_sql("ALTER TABLE trainer_frame_annotations ADD COLUMN fingerprint_json JSON")
        conn.commit()
    db = SessionLocal()
    try:
        seed_default_users(db)
        seed_default_camera(db)
    finally:
        db.close()

    pipeline_manager.ws_hub.bind_loop(asyncio.get_running_loop())
    pipeline_manager.start_enabled_cameras()
    mqtt_ingestor.start()
    logger.info("SentinelAI backend initialized.")
    yield
    mqtt_ingestor.stop()
    pipeline_manager.stop_all()
    logger.info("SentinelAI backend shut down cleanly.")


app = FastAPI(
    title="SentinelAI Smart Surveillance API",
    version="1.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=env_settings.cors_origin_list,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(routes_auth.router)
app.include_router(routes_cameras.router)
app.include_router(routes_reports.router)
app.include_router(routes_zones.router)
app.include_router(routes_incidents.router)
app.include_router(routes_sensors.router)
app.include_router(routes_system.router)
app.include_router(routes_trainer.router)
