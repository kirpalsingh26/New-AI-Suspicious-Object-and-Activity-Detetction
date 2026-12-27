from __future__ import annotations

from fastapi import APIRouter, Depends, HTTPException, Query
from fastapi.responses import Response
from sqlalchemy.orm import Session

from app.api.deps import get_current_user
from app.db.database import get_db
from app.db.models import User
from app.services.pipeline import pipeline_manager
from app.services.reports import build_report_data, render_report_csv, render_report_pdf

router = APIRouter(prefix="/api/cameras", tags=["reports"])


@router.get("/{camera_id}/report")
def generate_camera_report(
    camera_id: int,
    scope: str = Query(default="session", pattern="^(session|video|ab_loop)$"),
    fmt: str = Query(default="json", alias="format", pattern="^(json|csv|pdf)$"),
    _: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    try:
        report = build_report_data(db, camera_id, scope=scope)
    except ValueError as exc:
        raise HTTPException(status_code=404, detail=str(exc))

    rid = report["header"]["report_id"]
    if fmt == "csv":
        csv_text = render_report_csv(report)
        return Response(
            content=csv_text,
            media_type="text/csv",
            headers={"Content-Disposition": f'attachment; filename="{rid}.csv"'},
        )
    if fmt == "pdf":
        pdf_bytes = render_report_pdf(report, pipeline_manager.evidence.evidence_dir())
        return Response(
            content=pdf_bytes,
            media_type="application/pdf",
            headers={"Content-Disposition": f'attachment; filename="{rid}.pdf"'},
        )
    return report
