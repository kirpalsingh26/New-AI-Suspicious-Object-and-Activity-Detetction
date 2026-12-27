from __future__ import annotations

import io

import cv2
import numpy as np
from fastapi.testclient import TestClient

from app.core.config import env_settings
from app.main import app


def test_analyze_photo_endpoint_accepts_image_and_rejects_bad_ext():
    with TestClient(app) as client:
        login = client.post(
            "/api/auth/login",
            json={"username": env_settings.admin_username, "password": env_settings.admin_password},
        )
        assert login.status_code == 200, login.text
        headers = {"Authorization": f"Bearer {login.json()['access_token']}"}

        img = np.full((240, 320, 3), 200, dtype=np.uint8)
        ok, buf = cv2.imencode(".jpg", img)
        assert ok

        res = client.post(
            "/api/cameras/analyze-photo",
            headers=headers,
            files={"file": ("test_scene.jpg", io.BytesIO(buf.tobytes()), "image/jpeg")},
        )
        assert res.status_code == 200, res.text
        body = res.json()
        assert body["filename"] == "test_scene.jpg"
        assert body["width"] == 320 and body["height"] == 240
        assert body["annotated_image_data_url"].startswith("data:image/jpeg;base64,")
        assert "weapons" in body and "detections" in body

        bad = client.post(
            "/api/cameras/analyze-photo",
            headers=headers,
            files={"file": ("notes.txt", io.BytesIO(b"not an image"), "text/plain")},
        )
        assert bad.status_code == 400
