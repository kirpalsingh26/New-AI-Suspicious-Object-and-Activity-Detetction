from __future__ import annotations

from sqlalchemy.orm import Session

from app.core.config import env_settings
from app.core.security import hash_password
from app.db.models import Camera, User


def seed_default_users(db: Session) -> None:
    defaults = [
        (env_settings.admin_username, env_settings.admin_password, "admin", "System Administrator"),
        (env_settings.operator_username, env_settings.operator_password, "operator", "Control Room Operator"),
        (env_settings.viewer_username, env_settings.viewer_password, "viewer", "Read-Only Viewer"),
    ]
    for username, password, role, full_name in defaults:
        existing = db.query(User).filter(User.username == username).first()
        if not existing:
            db.add(
                User(
                    username=username,
                    full_name=full_name,
                    hashed_password=hash_password(password),
                    role=role,
                    is_active=True,
                )
            )
    db.commit()


def seed_default_camera(db: Session) -> None:
    """Ensure Live Surveillance has a default built-in webcam when no cameras exist yet."""
    if db.query(Camera).count() == 0:
        db.add(
            Camera(
                name="Built-in Webcam",
                source_type="webcam",
                source_uri="0",
                location="Local Device",
                zone_group="default",
                detector_mode="cctv",
                enabled=True,
                status="offline",
            )
        )
        db.commit()
