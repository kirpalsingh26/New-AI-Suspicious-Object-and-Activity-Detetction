import os
import tempfile
from pathlib import Path

from fastapi.testclient import TestClient

from app.core.config import env_settings
from app.main import app


def test_full_api_workflow():
    with TestClient(app) as client:
        # 1. Health endpoint works without auth
        r = client.get("/api/health")
        assert r.status_code == 200
        assert r.json()["status"] == "ok"

        # 2. Protected endpoints reject unauthenticated access
        assert client.get("/api/cameras").status_code == 401
        assert client.get("/api/incidents").status_code == 401

        # 3. Admin login
        login = client.post("/api/auth/login", json={"username": env_settings.admin_username, "password": env_settings.admin_password})
        assert login.status_code == 200
        token = login.json()["access_token"]
        headers = {"Authorization": f"Bearer {token}"}

        # 4. Viewer role cannot modify settings
        v_login = client.post("/api/auth/login", json={"username": env_settings.viewer_username, "password": env_settings.viewer_password})
        v_headers = {"Authorization": f"Bearer {v_login.json()['access_token']}"}
        assert client.patch("/api/settings", json={"patch": {"system": {"frame_skip": 2}}}, headers=v_headers).status_code == 403

        # 5. Model status reports honestly
        models = client.get("/api/models", headers=headers)
        assert models.status_code == 200
        keys = {m["model_key"]: m["status"] for m in models.json()}
        assert keys["detector"] == "ready"
        assert keys["tracker"] == "ready"
        assert keys["weapons"] in {"proxy", "ready"}
        assert keys["anomaly"] in {"unavailable", "ready"}

        # 6. Camera & Zone CRUD
        cam_r = client.post(
            "/api/cameras",
            json={"name": "Test Lab Cam", "source_type": "file", "source_uri": "data/samples/does_not_exist.mp4", "zone_group": "lab", "enabled": False},
            headers=headers,
        )
        assert cam_r.status_code == 201
        cam_id = cam_r.json()["id"]

        z_r = client.post(
            "/api/zones",
            json={"camera_id": cam_id, "name": "Desk Restricted", "zone_type": "restricted", "polygon_json": [[0.1, 0.1], [0.9, 0.1], [0.9, 0.9], [0.1, 0.9]]},
            headers=headers,
        )
        assert z_r.status_code == 201
        z_id = z_r.json()["id"]

        s_r = client.post(f"/api/zones/{z_id}/schedules", json={"name": "After hours", "days_of_week": [0, 1, 2, 3, 4], "start_time": "18:00", "end_time": "08:00"}, headers=headers)
        assert s_r.status_code == 201

        # 7. ESP32 HTTP ingest rejects bad key, accepts valid key
        bad = client.post("/api/sensors/ingest", json={"device_id": "esp32-real", "motion_detected": True})
        assert bad.status_code == 401
        ok_esp = client.post(
            "/api/sensors/ingest",
            headers={"X-Device-Key": env_settings.esp32_device_key},
            json={"device_id": "esp32-test-01", "zone_name": "lab", "camera_id": cam_id, "motion_detected": True, "distance_cm": 82.5},
        )
        assert ok_esp.status_code == 201
        assert ok_esp.json()["is_simulated"] is False

        # 8. Simulator endpoint explicitly tags simulated reading
        sim = client.post(f"/api/sensors/simulate?device_id=sim-01&zone_name=lab&camera_id={cam_id}", headers=headers)
        assert sim.status_code == 201
        assert sim.json()["is_simulated"] is True

        # 9. Dashboard, analytics, export, audit logs
        assert client.get("/api/dashboard/summary", headers=headers).status_code == 200
        assert client.get("/api/analytics", headers=headers).status_code == 200
        assert client.get("/api/incidents/export", headers=headers).status_code == 200
        assert client.get("/api/audit-logs", headers=headers).status_code == 200

        # 10. Path traversal rejected on evidence download
        assert client.get("/api/incidents/evidence/..%2F..%2F.env", headers=headers).status_code in {400, 404}

        # Cleanup test camera
        assert client.delete(f"/api/cameras/{cam_id}", headers=headers).status_code == 204
