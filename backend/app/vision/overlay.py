from __future__ import annotations

from typing import Any

import cv2
import numpy as np

from app.vision.types import FrameAnalysis

POSE_EDGES = [
    (5, 6), (5, 7), (7, 9), (6, 8), (8, 10),
    (5, 11), (6, 12), (11, 12),
    (11, 13), (13, 15), (12, 14), (14, 16),
]

HAND_EDGES = [
    (0, 1), (1, 2), (2, 3), (3, 4),
    (0, 5), (5, 6), (6, 7), (7, 8),
    (5, 9), (9, 10), (10, 11), (11, 12),
    (9, 13), (13, 14), (14, 15), (15, 16),
    (13, 17), (17, 18), (18, 19), (19, 20), (0, 17),
]


def _hex_to_bgr(color: str) -> tuple[int, int, int]:
    c = color.lstrip("#")
    if len(c) == 6:
        return (int(c[4:6], 16), int(c[2:4], 16), int(c[0:2], 16))
    return (0, 0, 239)


def render_overlay(
    frame: np.ndarray,
    analysis: FrameAnalysis,
    zones: list[dict[str, Any]] | None = None,
    show_boxes: bool = True,
    show_ids: bool = True,
    show_skeleton: bool = True,
    show_hands: bool = True,
    show_zones: bool = True,
    show_trails: bool = True,
    blur_faces: bool = False,
) -> np.ndarray:
    canvas = frame.copy()
    h, w = canvas.shape[:2]

    # Zones
    if show_zones and zones:
        overlay = canvas.copy()
        for z in zones:
            if not z.get("enabled", True):
                continue
            pts_norm = z.get("polygon_json") or []
            if len(pts_norm) < 3:
                continue
            pts = np.array([[int(p[0] * w), int(p[1] * h)] for p in pts_norm], dtype=np.int32)
            bgr = _hex_to_bgr(z.get("color", "#ef4444"))
            cv2.fillPoly(overlay, [pts], bgr)
            cv2.polylines(canvas, [pts], True, bgr, 2)
            cv2.putText(
                canvas,
                str(z.get("name", "Zone")),
                (int(pts[0][0]) + 4, max(18, int(pts[0][1]) - 6)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.55,
                bgr,
                2,
                cv2.LINE_AA,
            )
        cv2.addWeighted(overlay, 0.16, canvas, 0.84, 0, canvas)

    # Optional privacy face blur
    if blur_faces:
        for tr in analysis.tracks:
            if tr.face and tr.face.bbox:
                fx1, fy1, fx2, fy2 = [int(v) for v in tr.face.bbox]
                fx1, fy1 = max(0, fx1), max(0, fy1)
                fx2, fy2 = min(w, fx2), min(h, fy2)
                if fx2 > fx1 and fy2 > fy1:
                    roi = canvas[fy1:fy2, fx1:fx2]
                    canvas[fy1:fy2, fx1:fx2] = cv2.GaussianBlur(roi, (31, 31), 0)
            elif tr.class_name == "person":
                x1, y1, x2, y2 = [int(v) for v in tr.bbox]
                fy2 = int(y1 + (y2 - y1) * 0.25)
                fx1, fy1, fx2, fy2 = max(0, x1), max(0, y1), min(w, x2), min(h, fy2)
                if fx2 > fx1 and fy2 > fy1:
                    roi = canvas[fy1:fy2, fx1:fx2]
                    canvas[fy1:fy2, fx1:fx2] = cv2.GaussianBlur(roi, (31, 31), 0)

    # Tracks, boxes, trails, pose, hands
    for tr in analysis.tracks:
        x1, y1, x2, y2 = [int(v) for v in tr.bbox]
        in_restricted = bool(tr.in_zones)
        color = (0, 69, 255) if in_restricted else (240, 180, 40) if tr.class_name == "person" else (120, 220, 120)

        if show_trails and len(tr.trajectory) >= 2:
            pts = np.array([[int(p[0]), int(p[1])] for p in tr.trajectory], dtype=np.int32)
            cv2.polylines(canvas, [pts], False, color, 2, cv2.LINE_AA)

        if show_boxes:
            cv2.rectangle(canvas, (x1, y1), (x2, y2), color, 2)
            label_parts = [tr.class_name]
            if show_ids:
                label_parts.append(f"#{tr.track_id}")
            label_parts.append(f"{tr.confidence:.2f}")
            if tr.class_name == "person" and tr.activity:
                label_parts.append(tr.activity)
            label = " ".join(label_parts)
            (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.48, 1)
            ly = max(th + 6, y1)
            cv2.rectangle(canvas, (x1, ly - th - 6), (x1 + tw + 6, ly), color, -1)
            cv2.putText(canvas, label, (x1 + 3, ly - 4), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (15, 15, 20), 1, cv2.LINE_AA)

        if show_skeleton and tr.pose and tr.pose.keypoints:
            kps = tr.pose.keypoints
            for a, b in POSE_EDGES:
                if a < len(kps) and b < len(kps) and kps[a][2] > 0.3 and kps[b][2] > 0.3:
                    cv2.line(canvas, (int(kps[a][0]), int(kps[a][1])), (int(kps[b][0]), int(kps[b][1])), (80, 240, 240), 2)
            for kp in kps:
                if kp[2] > 0.3:
                    cv2.circle(canvas, (int(kp[0]), int(kp[1])), 3, (0, 255, 255), -1)

        if show_hands and tr.hands:
            for hand in tr.hands:
                hcol = (0, 255, 128) if not hand.raised else (0, 140, 255)
                pts = hand.landmarks
                for a, b in HAND_EDGES:
                    if a < len(pts) and b < len(pts):
                        cv2.line(canvas, (int(pts[a][0]), int(pts[a][1])), (int(pts[b][0]), int(pts[b][1])), hcol, 1)
                for p in pts:
                    cv2.circle(canvas, (int(p[0]), int(p[1])), 2, hcol, -1)

    # Weapon highlights (always shown, even when not linked to a hand)
    for wp in analysis.weapons:
        wx1, wy1, wx2, wy2 = [int(v) for v in wp.bbox]
        wcol = (0, 0, 255) if wp.group_type == "firearm" else (0, 120, 255)
        cv2.rectangle(canvas, (wx1, wy1), (wx2, wy2), wcol, 3)
        link_txt = f"#{wp.linked_track_id}:{wp.linked_hand}" if wp.linked_track_id is not None else "unlinked"
        object_tag = f"object #{wp.object_id}" if wp.object_id is not None else "object unknown"
        review_tag = " | REVIEW" if wp.review_required else ""
        tag = f"WEAPON: {wp.class_name} ({wp.confidence:.2f}, {object_tag}, {link_txt}) {wp.consecutive_hits}/{wp.window_size}{review_tag}"
        cv2.putText(canvas, tag, (wx1, max(20, wy1 - 6)), cv2.FONT_HERSHEY_SIMPLEX, 0.52, wcol, 2, cv2.LINE_AA)

    # Minimal HUD
    hud = f"CAM {analysis.camera_id} | {analysis.fps:.1f} FPS | {analysis.inference_ms:.0f}ms | People: {analysis.crowd_count}"
    cv2.rectangle(canvas, (8, 8), (8 + len(hud) * 8 + 16, 32), (15, 20, 30), -1)
    cv2.putText(canvas, hud, (14, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (220, 240, 255), 1, cv2.LINE_AA)
    return canvas
