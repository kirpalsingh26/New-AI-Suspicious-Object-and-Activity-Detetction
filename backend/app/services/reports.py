from __future__ import annotations

import csv
import io
import uuid
from collections import Counter
from datetime import datetime, timezone
from typing import Any

from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import mm
from reportlab.platypus import (
    KeepTogether,
    Paragraph,
    SimpleDocTemplate,
    Spacer,
    Table,
    TableStyle,
)
from sqlalchemy.orm import Session, joinedload

from app.db.models import Alert, Camera, EventRecord, ModelVersion, TrackRecord
from app.events.weapon_grouping import group_weapon_detections
from app.services.pipeline import pipeline_manager

# Warm light palette aligned with the dashboard UI
COL_INK = colors.HexColor("#2B2A27")
COL_MUTED = colors.HexColor("#6B675E")
COL_BORDER = colors.HexColor("#E6E2D8")
COL_SUBTLE = colors.HexColor("#F2F0E9")
COL_ACCENT = colors.HexColor("#A94F30")
COL_CRITICAL = colors.HexColor("#B3261E")
COL_HIGH = colors.HexColor("#B45309")
COL_MEDIUM = colors.HexColor("#8A6D00")
COL_LOW = colors.HexColor("#3F6B4F")


def _fmt_mmss(sec: float | None) -> str:
    if sec is None or sec < 0:
        return "—"
    m = int(sec // 60)
    s = sec - m * 60
    return f"{m:02d}:{s:04.1f}"


def _severity_color(sev: str) -> colors.Color:
    s = (sev or "").lower()
    if s == "critical":
        return COL_CRITICAL
    if s == "high":
        return COL_HIGH
    if s == "medium":
        return COL_MEDIUM
    if s == "low":
        return COL_LOW
    return COL_MUTED


def build_report_data(db: Session, camera_id: int, scope: str = "session") -> dict[str, Any]:
    """Build text-only surveillance report purely from stored data.

    Never includes images/snapshots and never writes any files to disk.
    """
    cam = db.query(Camera).filter(Camera.id == camera_id).first()
    if not cam:
        raise ValueError("Camera not found")

    pipe = pipeline_manager.pipelines.get(camera_id)
    now_dt = datetime.now(timezone.utc)
    report_id = f"RPT-{now_dt.strftime('%Y%m%d-%H%M%S')}-{uuid.uuid4().hex[:6].upper()}"

    playback = pipe.capture.timeline_state() if pipe else {}
    loop_start = playback.get("loop_start_s")
    loop_end = playback.get("loop_end_s")
    duration_s = float(playback.get("duration_s") or 0.0)

    effective_scope = scope
    if scope == "ab_loop" and (loop_start is None or loop_end is None):
        effective_scope = "video" if cam.source_type == "file" else "session"

    # Pull all real stored alerts + events for this camera, deduplicated by event_id
    alerts_q = (
        db.query(Alert)
        .join(EventRecord, Alert.event_id == EventRecord.id)
        .options(joinedload(Alert.event))
        .filter(Alert.camera_id == camera_id)
        .order_by(EventRecord.start_time.asc())
        .all()
    )

    seen_event_ids: set[int] = set()
    timeline_events: list[dict[str, Any]] = []
    for a in alerts_q:
        if a.event_id in seen_event_ids:
            continue
        ev = a.event
        expl = ev.explanation_json or {}
        media_t = expl.get("media_time_s")

        if effective_scope == "session" and pipe:
            ev_dt = ev.created_at if ev.created_at.tzinfo else ev.created_at.replace(tzinfo=timezone.utc)
            if ev_dt < pipe.session_started_at:
                continue
        elif effective_scope == "ab_loop" and loop_start is not None and loop_end is not None:
            if media_t is None or not (float(loop_start) <= float(media_t) <= float(loop_end)):
                continue

        seen_event_ids.add(a.event_id)
        rule_or_model = str(expl.get("rule") or expl.get("model") or ev.event_type)
        ai_rev = a.ai_review_json if isinstance(a.ai_review_json, dict) else None

        timeline_events.append({
            "alert_id": a.id,
            "event_id": ev.id,
            "timestamp": ev.start_time.isoformat(),
            "media_time_s": float(media_t) if media_t is not None else None,
            "event_type": ev.event_type,
            "label": ev.label,
            "weapon_object_id": expl.get("weapon_object_id") if ev.event_type == "weapon_held" else None,
            "weapon_object_key": expl.get("weapon_object_key") if ev.event_type == "weapon_held" else None,
            "weapon_group_id": expl.get("weapon_group_id") if ev.event_type == "weapon_held" else None,
            "bbox": expl.get("bbox") if ev.event_type == "weapon_held" else None,
            "first_seen_s": expl.get("first_seen_s") if ev.event_type == "weapon_held" else None,
            "last_seen_s": expl.get("last_seen_s") if ev.event_type == "weapon_held" else None,
            "weapon_class": expl.get("weapon_class") if ev.event_type == "weapon_held" else None,
            "track_ids": ev.track_ids_json or [],
            "severity": a.severity,
            "confidence": round(float(ev.confidence), 3),
            "rule_or_model": rule_or_model,
            "operator_status": a.status,
            "summary": a.message,
            "gemini_review": {
                "verdict": a.ai_verdict,
                "disagreement": bool(a.ai_disagreement),
                "description": ai_rev.get("description", "") if ai_rev else "",
                "reason": ai_rev.get("reason", "") if ai_rev else "",
                "status": ai_rev.get("status", "") if ai_rev else "",
            }
            if a.ai_verdict
            else None,
        })

    track_rows = db.query(TrackRecord).filter(TrackRecord.camera_id == camera_id).all()
    unique_track_ids = sorted(
        set(t.track_id for t in track_rows) | (set(pipe.seen_track_ids) if pipe else set())
    )
    objects_detected = sorted(
        set(t.class_name for t in track_rows) | (set(pipe.seen_object_classes) if pipe else set())
    )
    # ONE weapon per person (unless 2 separate non-overlapping objects in different hands >= 10 frames)
    if pipe and getattr(pipe, "weapon_tracker", None) and pipe.weapon_tracker.episodes:
        possible_weapons_list = [
            {k: v for k, v in w.items() if k != "_episode_ids"}
            for w in pipe.weapon_tracker.snapshot(min_detections=2)
        ]
        # Filter by AB-loop range if active
        if effective_scope == "ab_loop" and loop_start is not None and loop_end is not None:
            possible_weapons_list = [
                w for w in possible_weapons_list
                if (
                    w.get("first_seen_s") is not None
                    and w.get("last_seen_s") is not None
                    and float(w["last_seen_s"]) >= float(loop_start)
                    and float(w["first_seen_s"]) <= float(loop_end)
                )
            ]
    else:
        raw_weapon_items: list[dict[str, Any]] = []
        for e in timeline_events:
            if "weapon" in e["event_type"].lower():
                raw_weapon_items.append({
                    "class_name": e.get("weapon_class") or e["label"],
                    "confidence": float(e["confidence"]),
                    "bbox": e.get("bbox"),
                    "holder_id": e["track_ids"][0] if e["track_ids"] else None,
                    "timestamp": datetime.fromisoformat(e["timestamp"]).timestamp(),
                    "media_time_s": e.get("media_time_s"),
                    "object_id": e.get("weapon_object_id"),
                    "object_key": e.get("weapon_object_key"),
                    "source_model": e.get("rule_or_model"),
                })
        possible_weapons_list = group_weapon_detections(raw_weapon_items, max_gap_s=5.0)
    possible_weapons = [w["display_text"] for w in possible_weapons_list]

    # Remove losing weapon labels from timeline_events so report/PDF/CSV only ever show the winner
    # without silently downgrading a stored critical alert's severity.
    winner_by_holder = {w["holder_id"]: w for w in possible_weapons_list if w.get("holder_id") is not None}
    for e in timeline_events:
        if e["event_type"] == "weapon_held" and e["track_ids"]:
            win = winner_by_holder.get(e["track_ids"][0])
            if win is not None:
                e["label"] = win["type"]
                if e["severity"] != "critical":
                    e["severity"] = win["severity"]
                e["confidence"] = win["best_confidence"]

    by_type = dict(Counter(e["event_type"] for e in timeline_events))
    by_severity = dict(Counter(e["severity"] for e in timeline_events))
    by_status = dict(Counter(e["operator_status"] for e in timeline_events))
    critical_alerts = sum(1 for e in timeline_events if e["severity"] == "critical")
    peak_people = int(pipe.peak_people_count) if pipe else 0

    if effective_scope == "ab_loop" and loop_start is not None and loop_end is not None:
        time_range = f"{_fmt_mmss(float(loop_start))} – {_fmt_mmss(float(loop_end))}"
        range_duration_s = max(0.0, float(loop_end) - float(loop_start))
    elif effective_scope == "video" and cam.source_type == "file" and duration_s > 0:
        time_range = f"00:00.0 – {_fmt_mmss(duration_s)}"
        range_duration_s = duration_s
    elif pipe:
        elapsed = max(0.0, (now_dt - pipe.session_started_at).total_seconds())
        time_range = f"{pipe.session_started_at.strftime('%H:%M:%S')} – {now_dt.strftime('%H:%M:%S')} UTC"
        range_duration_s = elapsed
    else:
        time_range = "No active session"
        range_duration_s = 0.0

    model_rows = db.query(ModelVersion).order_by(ModelVersion.model_key.asc()).all()
    models_info = [
        {"model_key": m.model_key, "provider": m.provider, "version": m.version, "status": m.status}
        for m in model_rows
    ]
    unavailable_features = [
        f"{m['model_key']} ({m['status']})" for m in models_info if m["status"] in {"unavailable", "proxy", "error"}
    ]

    return {
        "header": {
            "report_id": report_id,
            "camera_id": cam.id,
            "camera_name": cam.name,
            "source_type": cam.source_type,
            "detector_mode": getattr(cam, "detector_mode", "cctv"),
            "scope": effective_scope,
            "generated_at": now_dt.isoformat(),
            "date": now_dt.strftime("%Y-%m-%d"),
            "time_range": time_range,
            "duration_s": round(range_duration_s, 1),
            "duration_label": _fmt_mmss(range_duration_s),
        },
        "summary": {
            "total_events": len(timeline_events),
            "critical_alerts": critical_alerts,
            "unique_tracked_ids": len(unique_track_ids),
            "tracked_ids_note": "Tracked IDs are not guaranteed unique people (occlusion, re-entry, or camera resets can assign a new ID).",
            "peak_people_count": peak_people,
            "events_by_type": by_type,
            "events_by_severity": by_severity,
            "operator_status_counts": by_status,
            "objects_detected": objects_detected,
            "possible_weapons": possible_weapons_list,
            "possible_weapons_detected": possible_weapons,
        },
        "events": timeline_events,
        "deep_analysis": pipeline_manager.deep_analyzer.get_summary_for_report(camera_id),
        "system_info": {
            "fps": round(float(pipe.fps), 2) if pipe else 0.0,
            "models": models_info,
            "unavailable_or_proxy_features": unavailable_features,
        },
        "limitations": [
            "Automated detections and classifications can be wrong (false positives and false negatives) and always require human review.",
            "Tracked IDs are not guaranteed unique people.",
            "Looped playback / backward seeks are suppressed from alert persistence so repeated frames do not double-count events.",
            "Face analysis does not perform identity recognition or infer emotion, gender, race, or criminal intent.",
        ],
    }


def render_report_csv(report: dict[str, Any]) -> str:
    buf = io.StringIO()
    w = csv.writer(buf)
    h = report["header"]
    s = report["summary"]
    w.writerow(["# Report ID", h["report_id"]])
    w.writerow(["# Camera", h["camera_name"]])
    w.writerow(["# Scope", h["scope"]])
    w.writerow(["# Time Range", h["time_range"]])
    w.writerow(["# Duration", h["duration_label"]])
    w.writerow(["# Unique Tracked IDs (not guaranteed unique people)", s["unique_tracked_ids"]])
    w.writerow(["# Peak People Count", s["peak_people_count"]])
    w.writerow(["# Total Events", s["total_events"]])
    w.writerow(["# Critical Alerts", s["critical_alerts"]])
    w.writerow([])
    w.writerow(["# Possible Weapons (one entry per physical weapon)"])
    if s.get("possible_weapons"):
        w.writerow(["group_id", "type", "holder", "first_seen_s", "last_seen_s", "best_confidence", "detections_count", "review_required"])
        for pw in s["possible_weapons"]:
            w.writerow([
                pw["group_id"],
                pw["type"],
                pw["holder_label"],
                pw["first_seen_s"] if pw.get("first_seen_s") is not None else "",
                pw["last_seen_s"] if pw.get("last_seen_s") is not None else "",
                pw["best_confidence"],
                pw["detections_count"],
                pw["review_required"],
            ])
    else:
        w.writerow(["None recorded"])
    w.writerow([])
    w.writerow([
        "alert_id", "timestamp", "media_time_s", "event_type", "label", "weapon_object_id",
        "weapon_object_key", "track_ids",
        "severity", "confidence", "rule_or_model", "operator_status",
        "gemini_verdict", "gemini_disagreement", "gemini_reason", "summary",
    ])
    if not report["events"]:
        w.writerow(["No events recorded"])
    else:
        for e in report["events"]:
            g = e.get("gemini_review") or {}
            w.writerow([
                e["alert_id"],
                e["timestamp"],
                e["media_time_s"] if e["media_time_s"] is not None else "",
                e["event_type"],
                e["label"],
                e.get("weapon_object_id"),
                e.get("weapon_object_key"),
                ";".join(str(x) for x in e["track_ids"]),
                e["severity"],
                e["confidence"],
                e["rule_or_model"],
                e["operator_status"],
                g.get("verdict", ""),
                g.get("disagreement", ""),
                g.get("reason", ""),
                e["summary"],
            ])
    return buf.getvalue()


def render_report_pdf(report: dict[str, Any], _evidence_dir: Any = None) -> bytes:
    """Render a clean, text-only PDF report (zero images, never writes files to disk)."""
    buf = io.BytesIO()
    doc = SimpleDocTemplate(
        buf,
        pagesize=A4,
        leftMargin=16 * mm,
        rightMargin=16 * mm,
        topMargin=16 * mm,
        bottomMargin=16 * mm,
        title=f"SentinelAI Report {report['header']['report_id']}",
    )

    styles = getSampleStyleSheet()
    title_st = ParagraphStyle("TitleWarm", parent=styles["Heading1"], fontSize=18, textColor=COL_INK, spaceAfter=2)
    h2_st = ParagraphStyle("H2Warm", parent=styles["Heading2"], fontSize=12, textColor=COL_ACCENT, spaceBefore=12, spaceAfter=4)
    body_st = ParagraphStyle("BodyWarm", parent=styles["BodyText"], fontSize=8.5, textColor=COL_INK, leading=12)
    muted_st = ParagraphStyle("MutedWarm", parent=styles["BodyText"], fontSize=8, textColor=COL_MUTED, leading=11)

    h = report["header"]
    s = report["summary"]
    sys_info = report["system_info"]
    story: list[Any] = []

    # Header
    story.append(Paragraph("SentinelAI — Surveillance Report", title_st))
    story.append(
        Paragraph(
            f"Report ID: <b>{h['report_id']}</b> &nbsp;·&nbsp; Scope: <b>{h['scope'].replace('_', ' ')}</b> &nbsp;·&nbsp; Text-only (no images)",
            muted_st,
        )
    )
    story.append(Spacer(1, 6))

    meta_tbl = Table(
        [
            ["Camera / File", h["camera_name"], "Date", h["date"]],
            ["Source / Mode", f"{h['source_type']} ({h['detector_mode']})", "Time Range", h["time_range"]],
            ["Duration", h["duration_label"], "Live FPS", str(sys_info["fps"])],
        ],
        colWidths=[28 * mm, 64 * mm, 28 * mm, 58 * mm],
    )
    meta_tbl.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, -1), COL_SUBTLE),
        ("BOX", (0, 0), (-1, -1), 0.6, COL_BORDER),
        ("INNERGRID", (0, 0), (-1, -1), 0.4, COL_BORDER),
        ("FONTNAME", (0, 0), (0, -1), "Helvetica-Bold"),
        ("FONTNAME", (2, 0), (2, -1), "Helvetica-Bold"),
        ("TEXTCOLOR", (0, 0), (-1, -1), COL_INK),
        ("FONTSIZE", (0, 0), (-1, -1), 8.5),
        ("TOPPADDING", (0, 0), (-1, -1), 5),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 5),
    ]))
    story.append(meta_tbl)

    # 1. Summary (4 key numbers)
    story.append(Paragraph("Summary", h2_st))
    sum_tbl = Table(
        [
            ["Tracked IDs*", "Peak People", "Total Events", "Critical Alerts"],
            [str(s["unique_tracked_ids"]), str(s["peak_people_count"]), str(s["total_events"]), str(s["critical_alerts"])],
        ],
        colWidths=[44.5 * mm, 44.5 * mm, 44.5 * mm, 44.5 * mm],
    )
    sum_tbl.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), COL_SUBTLE),
        ("BACKGROUND", (0, 1), (-1, 1), colors.white),
        ("BOX", (0, 0), (-1, -1), 0.6, COL_BORDER),
        ("INNERGRID", (0, 0), (-1, -1), 0.4, COL_BORDER),
        ("FONTSIZE", (0, 0), (-1, 0), 8),
        ("TEXTCOLOR", (0, 0), (-1, 0), COL_MUTED),
        ("FONTSIZE", (0, 1), (-1, 1), 13),
        ("FONTNAME", (0, 1), (-1, 1), "Helvetica-Bold"),
        ("TEXTCOLOR", (0, 1), (2, 1), COL_INK),
        ("TEXTCOLOR", (3, 1), (3, 1), COL_CRITICAL if s["critical_alerts"] > 0 else COL_INK),
        ("ALIGN", (0, 0), (-1, -1), "CENTER"),
        ("TOPPADDING", (0, 0), (-1, -1), 5),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 5),
    ]))
    story.append(sum_tbl)
    story.append(Spacer(1, 3))
    story.append(Paragraph(f"* {s['tracked_ids_note']}", muted_st))

    # 2. Event Table (no images)
    story.append(Paragraph("Event Table", h2_st))
    if not report["events"]:
        empty_tbl = Table([["No events recorded"]], colWidths=[178 * mm])
        empty_tbl.setStyle(TableStyle([
            ("BACKGROUND", (0, 0), (-1, -1), COL_SUBTLE),
            ("BOX", (0, 0), (-1, -1), 0.6, COL_BORDER),
            ("TEXTCOLOR", (0, 0), (-1, -1), COL_MUTED),
            ("FONTSIZE", (0, 0), (-1, -1), 9.5),
            ("ALIGN", (0, 0), (-1, -1), "CENTER"),
            ("TOPPADDING", (0, 0), (-1, -1), 10),
            ("BOTTOMPADDING", (0, 0), (-1, -1), 10),
        ]))
        story.append(empty_tbl)
    else:
        rows: list[list[Any]] = [["Time", "Event", "Track ID", "Severity", "Conf.", "Status"]]
        style_cmds: list[Any] = [
            ("BACKGROUND", (0, 0), (-1, 0), COL_SUBTLE),
            ("TEXTCOLOR", (0, 0), (-1, 0), COL_MUTED),
            ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
            ("FONTSIZE", (0, 0), (-1, -1), 8),
            ("BOX", (0, 0), (-1, -1), 0.6, COL_BORDER),
            ("INNERGRID", (0, 0), (-1, -1), 0.4, COL_BORDER),
            ("VALIGN", (0, 0), (-1, -1), "TOP"),
            ("TOPPADDING", (0, 0), (-1, -1), 4),
            ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
        ]
        for r_idx, e in enumerate(report["events"], start=1):
            t_label = _fmt_mmss(e["media_time_s"]) if e["media_time_s"] is not None else e["timestamp"][11:19]
            ev_desc = e["label"]
            g = e.get("gemini_review")
            if g:
                flag = " (DISAGREEMENT)" if g.get("disagreement") else ""
                ev_desc += f"<br/><font color='#6B675E' size='7'>Gemini review: {g['verdict']}{flag}</font>"
            rows.append([
                t_label,
                Paragraph(ev_desc, body_st),
                ",".join(f"#{tid}" for tid in e["track_ids"]) or "—",
                e["severity"].upper(),
                f"{int(round(e['confidence'] * 100))}%",
                e["operator_status"].replace("_", " "),
            ])
            style_cmds.append(("TEXTCOLOR", (3, r_idx), (3, r_idx), _severity_color(e["severity"])))
            style_cmds.append(("FONTNAME", (3, r_idx), (3, r_idx), "Helvetica-Bold"))

        ev_tbl = Table(rows, colWidths=[20 * mm, 76 * mm, 20 * mm, 22 * mm, 14 * mm, 26 * mm], repeatRows=1)
        ev_tbl.setStyle(TableStyle(style_cmds))
        story.append(ev_tbl)

    # 3. Detected Objects & Possible Weapons (grouped: 1 entry per physical weapon)
    obj_block: list[Any] = [Paragraph("Detected Objects & Possible Weapons", h2_st)]
    objs_str = ", ".join(s["objects_detected"]) or "None recorded"
    by_type_str = ", ".join(f"{k}: {v}" for k, v in s["events_by_type"].items()) or "None"
    by_sev_str = ", ".join(f"{k.upper()}: {v}" for k, v in s["events_by_severity"].items()) or "None"
    obj_block.append(Paragraph(f"<b>Objects detected:</b> {objs_str}", body_st))
    obj_block.append(Paragraph(f"<b>Events by type:</b> {by_type_str}", body_st))
    obj_block.append(Paragraph(f"<b>Events by severity:</b> {by_sev_str}", body_st))
    pw_list = s.get("possible_weapons") or []
    if pw_list:
        obj_block.append(Spacer(1, 4))
        obj_block.append(Paragraph("<b>Possible weapons (one entry per physical object):</b>", body_st))
        pw_rows = [["Type", "Holder", "First–Last Seen", "Best Conf.", "Status"]]
        for pw in pw_list:
            seen_txt = (
                f"{_fmt_mmss(pw.get('first_seen_s'))} – {_fmt_mmss(pw.get('last_seen_s'))}"
                if pw.get("first_seen_s") is not None
                else "—"
            )
            pw_rows.append([
                pw["type"],
                pw["holder_label"],
                seen_txt,
                f"{int(round(float(pw['best_confidence']) * 100))}%",
                "Review" if pw.get("review_required") else "Grouped",
            ])
        pw_tbl = Table(pw_rows, colWidths=[56 * mm, 28 * mm, 44 * mm, 24 * mm, 26 * mm])
        pw_tbl.setStyle(TableStyle([
            ("BACKGROUND", (0, 0), (-1, 0), COL_SUBTLE),
            ("BOX", (0, 0), (-1, -1), 0.5, COL_BORDER),
            ("INNERGRID", (0, 0), (-1, -1), 0.4, COL_BORDER),
            ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
            ("FONTSIZE", (0, 0), (-1, -1), 8),
            ("TOPPADDING", (0, 0), (-1, -1), 3.5),
            ("BOTTOMPADDING", (0, 0), (-1, -1), 3.5),
        ]))
        obj_block.append(pw_tbl)
    else:
        wpn_str = ", ".join(s["possible_weapons_detected"]) or "None recorded"
        obj_block.append(Paragraph(f"<b>Possible weapons:</b> {wpn_str}", body_st))
    story.append(KeepTogether(obj_block))

    # 4. System Information & Limitations
    sys_block: list[Any] = [Paragraph("System Information", h2_st)]
    m_rows = [["Model", "Provider", "Version", "Status"]]
    for m in sys_info["models"]:
        m_rows.append([m["model_key"], m["provider"], m["version"], m["status"].upper()])
    mtbl = Table(m_rows, colWidths=[42 * mm, 48 * mm, 52 * mm, 36 * mm], repeatRows=1)
    mtbl.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), COL_SUBTLE),
        ("BOX", (0, 0), (-1, -1), 0.5, COL_BORDER),
        ("INNERGRID", (0, 0), (-1, -1), 0.4, COL_BORDER),
        ("FONTSIZE", (0, 0), (-1, -1), 8),
        ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
        ("TOPPADDING", (0, 0), (-1, -1), 3.5),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 3.5),
    ]))
    sys_block.append(mtbl)
    if sys_info["unavailable_or_proxy_features"]:
        sys_block.append(Spacer(1, 3))
        sys_block.append(Paragraph(
            f"<b>Unavailable / proxy features:</b> {', '.join(sys_info['unavailable_or_proxy_features'])}",
            muted_st,
        ))
    sys_block.append(Paragraph("Limitations", h2_st))
    for lim in report["limitations"]:
        sys_block.append(Paragraph(f"• {lim}", muted_st))
    story.append(KeepTogether(sys_block))

    doc.build(story)
    return buf.getvalue()
