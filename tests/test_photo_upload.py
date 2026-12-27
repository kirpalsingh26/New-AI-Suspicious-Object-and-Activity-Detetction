from __future__ import annotations

import io
from pathlib import Path

import cv2
import numpy as np
from fastapi.testclient import TestClient

from app.api import routes_cameras
from app.core.config import config_manager, env_settings
from app.main import app


def _login_headers(client: TestClient) -> dict[str, str]:
    login = client.post(
        "/api/auth/login",
        json={"username": env_settings.admin_username, "password": env_settings.admin_password},
    )
    assert login.status_code == 200, login.text
    return {"Authorization": f"Bearer {login.json()['access_token']}"}


def _cleanup_saved(body: dict) -> None:
    saved_name = body.get("saved_name")
    if saved_name:
        uploads_dir = config_manager.resolve_path(str(config_manager.get("system.uploads_dir", "data/uploads")))
        p = uploads_dir / saved_name
        if p.exists():
            p.unlink()


def test_analyze_photo_formats_and_no_detection_summary():
    with TestClient(app) as client:
        headers = _login_headers(client)

        # Blank neutral image -> expect 0 detections, 0 weapons, clean summary
        blank = np.full((240, 320, 3), 200, dtype=np.uint8)
        for ext, mime, fname in [
            (".jpg", "image/jpeg", "scene.jpg"),
            (".png", "image/png", "scene.png"),
            (".webp", "image/webp", "scene.webp"),
        ]:
            ok, buf = cv2.imencode(ext, blank)
            assert ok, f"OpenCV failed to encode {ext}"
            res = client.post(
                "/api/cameras/analyze-photo",
                headers=headers,
                files={"file": (fname, io.BytesIO(buf.tobytes()), mime)},
            )
            assert res.status_code == 200, f"{fname}: {res.text}"
            body = res.json()
            try:
                assert body["filename"] == fname
                assert body["width"] == 320 and body["height"] == 240
                assert body["annotated_image_data_url"].startswith("data:image/jpeg;base64,")
                assert body["weapons"] == []
                assert body["detections"] == []
                assert isinstance(body["raw_weapon_candidates"], list)
                assert body["summary"] == {
                    "total_objects": 0,
                    "people_count": 0,
                    "weapon_count": 0,
                    "highest_severity": "none",
                    "object_counts": {},
                }
            finally:
                _cleanup_saved(body)


def test_analyze_photo_large_valid_image():
    with TestClient(app) as client:
        headers = _login_headers(client)
        # 2560x1920 (~4.9 MP) valid JPEG
        large = np.full((1920, 2560, 3), 180, dtype=np.uint8)
        cv2.rectangle(large, (200, 200), (800, 900), (120, 120, 120), -1)
        ok, buf = cv2.imencode(".jpg", large, [int(cv2.IMWRITE_JPEG_QUALITY), 85])
        assert ok
        res = client.post(
            "/api/cameras/analyze-photo",
            headers=headers,
            files={"file": ("large_scene.jpg", io.BytesIO(buf.tobytes()), "image/jpeg")},
        )
        assert res.status_code == 200, res.text
        body = res.json()
        try:
            assert body["width"] == 2560 and body["height"] == 1920
            assert body["annotated_image_data_url"].startswith("data:image/jpeg;base64,")
        finally:
            _cleanup_saved(body)


def test_analyze_photo_rejects_heic_unsupported_empty_corrupt_and_oversized():
    with TestClient(app) as client:
        headers = _login_headers(client)

        # HEIC extension
        heic = client.post(
            "/api/cameras/analyze-photo",
            headers=headers,
            files={"file": ("IMG_1234.HEIC", io.BytesIO(b"\x00\x00\x00\x18ftypheic\x00\x00\x00\x00"), "image/heic")},
        )
        assert heic.status_code == 400
        assert "HEIC" in heic.json()["detail"]

        # HEIC renamed to .jpg (magic bytes check)
        renamed_heic = client.post(
            "/api/cameras/analyze-photo",
            headers=headers,
            files={"file": ("sneaky.jpg", io.BytesIO(b"\x00\x00\x00\x18ftypheic\x00\x00\x00\x00mif1heic"), "image/jpeg")},
        )
        assert renamed_heic.status_code == 400
        assert "HEIC" in renamed_heic.json()["detail"]

        # Unsupported extension
        bad_ext = client.post(
            "/api/cameras/analyze-photo",
            headers=headers,
            files={"file": ("notes.txt", io.BytesIO(b"not an image"), "text/plain")},
        )
        assert bad_ext.status_code == 400
        assert "Unsupported" in bad_ext.json()["detail"]

        # Empty file
        empty = client.post(
            "/api/cameras/analyze-photo",
            headers=headers,
            files={"file": ("empty.jpg", io.BytesIO(b""), "image/jpeg")},
        )
        assert empty.status_code == 400
        assert "empty" in empty.json()["detail"].lower()

        # Corrupt JPEG bytes
        corrupt = client.post(
            "/api/cameras/analyze-photo",
            headers=headers,
            files={"file": ("corrupt.jpg", io.BytesIO(b"\xff\xd8\xff\xe0not-real-jpeg-data"), "image/jpeg")},
        )
        assert corrupt.status_code == 400
        assert "decode" in corrupt.json()["detail"].lower()

        # Oversized (> MAX_PHOTO_BYTES)
        oversized_bytes = b"\x00" * (routes_cameras.MAX_PHOTO_BYTES + 10)
        too_big = client.post(
            "/api/cameras/analyze-photo",
            headers=headers,
            files={"file": ("huge.jpg", io.BytesIO(oversized_bytes), "image/jpeg")},
        )
        assert too_big.status_code == 413
        assert "too large" in too_big.json()["detail"].lower()
