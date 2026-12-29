from __future__ import annotations

from collections import Counter
from datetime import datetime, timedelta, timezone

from fastapi import APIRouter, Depends, HTTPException, Query, WebSocket, WebSocketDisconnect
from sqlalchemy.orm import Session

from app.api.deps import get_current_user, require_roles
from app.core.config import config_manager
from app.core.security import decode_access_token
from app.db.database import get_db
from app.db.models import Alert, AuditLog, Camera, EventRecord, ModelVersion, Sensor, SensorReading, TrackRecord, User
from app.schemas.common import AuditLogOut, ConfigPatch, ModelStatusOut
from app.services.audit import log_audit
from app.services.gemini_gateway import gemini_gateway
from app.services.pipeline import pipeline_manager

router = APIRouter(prefix="/api", tags=["system"])


@router.get("/health")
def health_check():
    return {
        "status": "ok",
        "app": config_manager.get("system.app_name", "SentinelAI Smart Surveillance"),
        "active_pipelines": len(pipeline_manager.pipelines),
        "timestamp": datetime.now(timezone.utc).isoformat(),
    }


@router.get("/dashboard/summary")
def dashboard_summary(_: User = Depends(get_current_user), db: Session = Depends(get_db)):
    cams = db.query(Camera).all()
    online_cams = sum(1 for c in cams if (c.id in pipeline_manager.pipelines and pipeline_manager.pipelines[c.id].capture.status == "online"))
    open_alerts = db.query(Alert).filter(Alert.status == "open").count()
    critical_open = db.query(Alert).filter(Alert.status == "open", Alert.severity == "critical").count()
    since_24h = datetime.now(timezone.utc) - timedelta(hours=24)
    events_24h = db.query(EventRecord).filter(EventRecord.created_at >= since_24h).count()
    sensors = db.query(Sensor).all()
    total_people_live = sum(
        (p.latest_analysis or {}).get("crowd_count", 0)
        for p in pipeline_manager.pipelines.values()
    )
    avg_fps = (
        round(sum(p.fps for p in pipeline_manager.pipelines.values()) / len(pipeline_manager.pipelines), 1)
        if pipeline_manager.pipelines else 0.0
    )
    return {
        "total_cameras": len(cams),
        "online_cameras": online_cams,
        "live_people_count": total_people_live,
        "open_alerts": open_alerts,
        "critical_open_alerts": critical_open,
        "events_24h": events_24h,
        "total_sensors": len(sensors),
        "simulated_sensors": sum(1 for s in sensors if s.is_simulated),
        "avg_fps": avg_fps,
        "anomaly_threshold": pipeline_manager.anomaly.threshold,
    }


@router.get("/analytics")
def get_analytics(
    days: int = Query(default=7, ge=1, le=90),
    _: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    since = datetime.now(timezone.utc) - timedelta(days=days)
    alerts = db.query(Alert).filter(Alert.created_at >= since).all()
    events = db.query(EventRecord).filter(EventRecord.created_at >= since).all()

    by_severity = Counter(a.severity for a in alerts)
    by_status = Counter(a.status for a in alerts)
    by_type = Counter(e.event_type for e in events)
    by_day: Counter[str] = Counter()
    for e in events:
        by_day[e.created_at.strftime("%Y-%m-%d")] += 1

    reviewed_count = sum(1 for a in alerts if a.status in {"verified", "false_alarm"})
    false_count = sum(1 for a in alerts if a.status == "false_alarm")
    false_alert_rate = round(false_count / reviewed_count, 3) if reviewed_count > 0 else None

    correlated_events = sum(1 for e in events if e.correlation_group_id)

    # Track heatmap from live pipelines + DB trajectory samples
    heatmap = pipeline_manager.get_combined_heatmap()
    if len(heatmap) < 50:
        recent_tracks = db.query(TrackRecord).order_by(TrackRecord.last_seen.desc()).limit(200).all()
        for t in recent_tracks:
            for pt in (t.trajectory_json or [])[-5:]:
                if len(pt) == 2:
                    heatmap.append([min(1.0, max(0.0, pt[0] / 640.0)), min(1.0, max(0.0, pt[1] / 480.0))])

    recent_anomalies = [
        {
            "id": e.id,
            "camera_id": e.camera_id,
            "confidence": e.confidence,
            "summary_text": e.summary_text,
            "created_at": e.created_at.isoformat(),
        }
        for e in sorted(events, key=lambda x: x.created_at, reverse=True)
        if e.event_type == "anomaly"
    ][:20]

    return {
        "days": days,
        "total_events": len(events),
        "total_alerts": len(alerts),
        "reviewed_alerts": reviewed_count,
        "false_alert_rate": false_alert_rate,
        "correlated_events": correlated_events,
        "by_severity": dict(by_severity),
        "by_status": dict(by_status),
        "by_type": dict(by_type),
        "trend_daily": [{"date": k, "count": v} for k, v in sorted(by_day.items())],
        "heatmap_points": heatmap[:1000],
        "recent_anomalies": recent_anomalies,
        "sensor_readings_count": db.query(SensorReading).filter(SensorReading.timestamp >= since).count(),
    }


@router.get("/models", response_model=list[ModelStatusOut])
def list_models(_: User = Depends(get_current_user), db: Session = Depends(get_db)):
    pipeline_manager.sync_model_statuses(db)
    rows = db.query(ModelVersion).order_by(ModelVersion.model_key.asc()).all()
    # Attach live latency/FPS metrics honestly
    all_lats = [v for p in pipeline_manager.pipelines.values() for v in list(p.inference_latencies)]
    avg_lat = round(sum(all_lats) / len(all_lats), 1) if all_lats else None
    out: list[ModelStatusOut] = []
    for r in rows:
        metrics = dict(r.metrics_json or {})
        if r.model_key == "detector" and avg_lat is not None:
            metrics["live_avg_pipeline_ms"] = avg_lat
        out.append(
            ModelStatusOut(
                model_key=r.model_key,
                provider=r.provider,
                version=r.version,
                file_path=r.file_path,
                status=r.status,
                details=r.details,
                metrics_json=metrics,
                updated_at=r.updated_at,
            )
        )
    return out


@router.get("/activities/live")
def live_activities(_: User = Depends(get_current_user)):
    """Current live tracks across all running cameras with pose, hands, and privacy-safe face state."""
    cameras = []
    for cid, p in pipeline_manager.pipelines.items():
        st = p.latest_analysis or {}
        cameras.append({
            "camera_id": cid,
            "camera_name": p.camera_name,
            "status": p.capture.status,
            "crowd_count": st.get("crowd_count", 0),
            "mean_speed": st.get("mean_speed", 0.0),
            "anomaly_score": st.get("anomaly_score"),
            "tracks": st.get("tracks", []),
            "weapons": st.get("weapons", []),
        })
    return {"cameras": cameras}


@router.get("/settings")
def get_settings(_: User = Depends(get_current_user)):
    return config_manager.get_all()


@router.patch("/settings")
def update_settings(
    payload: ConfigPatch,
    admin: User = Depends(require_roles("admin")),
    db: Session = Depends(get_db),
):
    updated = config_manager.update(payload.patch)
    pipeline_manager.reload_config()
    log_audit(db, "settings_updated", user=admin, resource_type="config", details=payload.patch)
    return updated


@router.get("/audit-logs", response_model=list[AuditLogOut])
def get_audit_logs(
    limit: int = Query(default=100, ge=1, le=500),
    _: User = Depends(require_roles("admin", "operator")),
    db: Session = Depends(get_db),
):
    return db.query(AuditLog).order_by(AuditLog.created_at.desc()).limit(limit).all()


@router.get("/system/gemini-quota")
def get_gemini_quota(_: User = Depends(get_current_user)):
    return gemini_gateway.quota_snapshot()


@router.get("/system/gemini-logs")
def get_gemini_logs(
    limit: int = Query(default=100, ge=1, le=500),
    _: User = Depends(require_roles("admin", "operator")),
):
    return gemini_gateway.recent_logs(limit=limit)


@router.post("/evidence/cleanup")
def cleanup_evidence(admin: User = Depends(require_roles("admin")), db: Session = Depends(get_db)):
    removed = pipeline_manager.evidence.cleanup_expired(db)
    log_audit(db, "evidence_cleanup", user=admin, resource_type="evidence", details={"removed": removed})
    return {"removed": removed}


@router.websocket("/ws/live")
async def ws_live(websocket: WebSocket):
    token = websocket.query_params.get("token")
    if not token or not decode_access_token(token):
        await websocket.close(code=1008)
        return
    await pipeline_manager.ws_hub.register(websocket)
    try:
        while True:
            # Keep alive; ignore client pings
            await websocket.receive_text()
    except WebSocketDisconnect:
        pipeline_manager.ws_hub.unregister(websocket)
    except Exception:
        pipeline_manager.ws_hub.unregister(websocket)
