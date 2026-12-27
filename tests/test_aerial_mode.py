from fastapi.testclient import TestClient

from app.core.config import env_settings
from app.main import app


def test_per_camera_aerial_mode_preserves_cctv_detector():
    with TestClient(app) as client:
        tok = client.post(
            "/api/auth/login",
            json={"username": env_settings.admin_username, "password": env_settings.admin_password},
        ).json()["access_token"]
        headers = {"Authorization": f"Bearer {tok}"}

        # Both detectors exist separately; CCTV detector is NOT replaced
        models = {m["model_key"]: m for m in client.get("/api/models", headers=headers).json()}
        assert "detector" in models
        assert "yolo11n.pt" in (models["detector"]["file_path"] or "")
        assert models["detector"]["status"] == "ready"
        assert "aerial_detector" in models
        assert "visdrone.pt" in (models["aerial_detector"]["file_path"] or "")

        # Default camera uses cctv mode
        c1 = client.post(
            "/api/cameras",
            json={"name": "CCTV Cam", "source_type": "file", "source_uri": "data/samples/missing.mp4", "enabled": False},
            headers=headers,
        )
        assert c1.status_code == 201
        assert c1.json()["detector_mode"] == "cctv"
        cid1 = c1.json()["id"]

        # Drone camera uses aerial mode
        c2 = client.post(
            "/api/cameras",
            json={"name": "Drone Cam", "source_type": "file", "source_uri": "data/samples/missing.mp4", "detector_mode": "aerial", "enabled": False},
            headers=headers,
        )
        assert c2.status_code == 201
        assert c2.json()["detector_mode"] == "aerial"
        cid2 = c2.json()["id"]

        # Switch existing camera mode
        upd = client.patch(f"/api/cameras/{cid1}", json={"detector_mode": "aerial"}, headers=headers)
        assert upd.status_code == 200
        assert upd.json()["detector_mode"] == "aerial"

        client.delete(f"/api/cameras/{cid1}", headers=headers)
        client.delete(f"/api/cameras/{cid2}", headers=headers)
