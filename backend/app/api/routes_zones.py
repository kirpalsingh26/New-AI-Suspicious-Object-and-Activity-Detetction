from __future__ import annotations

from fastapi import APIRouter, Depends, HTTPException, Query, Response, status
from sqlalchemy.orm import Session

from app.api.deps import get_current_user, require_roles
from app.db.database import get_db
from app.db.models import Camera, Schedule, User, Zone
from app.schemas.common import ScheduleCreate, ScheduleOut, ZoneCreate, ZoneOut, ZoneUpdate
from app.services.audit import log_audit
from app.services.pipeline import pipeline_manager

router = APIRouter(prefix="/api/zones", tags=["zones"])


@router.get("", response_model=list[ZoneOut])
def list_zones(camera_id: int | None = Query(default=None), _: User = Depends(get_current_user), db: Session = Depends(get_db)):
    q = db.query(Zone)
    if camera_id is not None:
        q = q.filter(Zone.camera_id == camera_id)
    return q.order_by(Zone.id.asc()).all()


@router.post("", response_model=ZoneOut, status_code=status.HTTP_201_CREATED)
def create_zone(payload: ZoneCreate, user: User = Depends(require_roles("admin", "operator")), db: Session = Depends(get_db)):
    if not db.query(Camera).filter(Camera.id == payload.camera_id).first():
        raise HTTPException(status_code=404, detail="Camera not found")
    z = Zone(**payload.model_dump())
    db.add(z)
    db.commit()
    db.refresh(z)
    pipeline_manager.refresh_zones(z.camera_id)
    log_audit(db, "zone_created", user=user, resource_type="zone", resource_id=z.id, details={"name": z.name, "camera_id": z.camera_id})
    return z


@router.patch("/{zone_id}", response_model=ZoneOut)
def update_zone(zone_id: int, payload: ZoneUpdate, user: User = Depends(require_roles("admin", "operator")), db: Session = Depends(get_db)):
    z = db.query(Zone).filter(Zone.id == zone_id).first()
    if not z:
        raise HTTPException(status_code=404, detail="Zone not found")
    for k, v in payload.model_dump(exclude_unset=True).items():
        setattr(z, k, v)
    db.commit()
    db.refresh(z)
    pipeline_manager.refresh_zones(z.camera_id)
    log_audit(db, "zone_updated", user=user, resource_type="zone", resource_id=z.id)
    return z


@router.delete("/{zone_id}", status_code=status.HTTP_204_NO_CONTENT)
def delete_zone(zone_id: int, user: User = Depends(require_roles("admin", "operator")), db: Session = Depends(get_db)):
    z = db.query(Zone).filter(Zone.id == zone_id).first()
    if not z:
        raise HTTPException(status_code=404, detail="Zone not found")
    cid = z.camera_id
    db.delete(z)
    db.commit()
    pipeline_manager.refresh_zones(cid)
    log_audit(db, "zone_deleted", user=user, resource_type="zone", resource_id=zone_id)
    return Response(status_code=status.HTTP_204_NO_CONTENT)


@router.post("/{zone_id}/schedules", response_model=ScheduleOut, status_code=status.HTTP_201_CREATED)
def add_schedule(zone_id: int, payload: ScheduleCreate, user: User = Depends(require_roles("admin", "operator")), db: Session = Depends(get_db)):
    z = db.query(Zone).filter(Zone.id == zone_id).first()
    if not z:
        raise HTTPException(status_code=404, detail="Zone not found")
    s = Schedule(zone_id=zone_id, **payload.model_dump())
    db.add(s)
    db.commit()
    db.refresh(s)
    pipeline_manager.refresh_zones(z.camera_id)
    log_audit(db, "schedule_added", user=user, resource_type="schedule", resource_id=s.id)
    return s


@router.delete("/schedules/{schedule_id}", status_code=status.HTTP_204_NO_CONTENT)
def delete_schedule(schedule_id: int, user: User = Depends(require_roles("admin", "operator")), db: Session = Depends(get_db)):
    s = db.query(Schedule).filter(Schedule.id == schedule_id).first()
    if not s:
        raise HTTPException(status_code=404, detail="Schedule not found")
    cid = s.zone.camera_id
    db.delete(s)
    db.commit()
    pipeline_manager.refresh_zones(cid)
    log_audit(db, "schedule_deleted", user=user, resource_type="schedule", resource_id=schedule_id)
    return Response(status_code=status.HTTP_204_NO_CONTENT)
