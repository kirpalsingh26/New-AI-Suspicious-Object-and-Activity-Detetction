from __future__ import annotations

from sqlalchemy.orm import Session

from app.core.config import env_settings
from app.core.security import hash_password
from app.db.models import User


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
