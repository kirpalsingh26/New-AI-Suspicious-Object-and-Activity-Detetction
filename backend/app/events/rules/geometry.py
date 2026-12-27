from __future__ import annotations

from datetime import datetime
from typing import Any


def point_in_polygon(px: float, py: float, polygon: list[list[float]]) -> bool:
    """Ray-casting point-in-polygon check. Coordinates can be normalized [0,1] or pixels."""
    n = len(polygon)
    if n < 3:
        return False
    inside = False
    j = n - 1
    for i in range(n):
        xi, yi = polygon[i][0], polygon[i][1]
        xj, yj = polygon[j][0], polygon[j][1]
        intersects = ((yi > py) != (yj > py)) and (
            px < (xj - xi) * (py - yi) / ((yj - yi) if (yj - yi) != 0 else 1e-12) + xi
        )
        if intersects:
            inside = not inside
        j = i
    return inside


def is_schedule_active(schedules: list[dict[str, Any]], now_dt: datetime) -> bool:
    """Return True if no schedules exist (always active) or at least one enabled schedule matches now_dt."""
    if not schedules:
        return True
    enabled = [s for s in schedules if s.get("enabled", True)]
    if not enabled:
        return False
    weekday = now_dt.weekday()  # 0=Mon..6=Sun
    hhmm = now_dt.strftime("%H:%M")
    for s in enabled:
        days = s.get("days_of_week") or list(range(7))
        if weekday not in days:
            continue
        start = str(s.get("start_time", "00:00"))
        end = str(s.get("end_time", "23:59"))
        if start <= end:
            if start <= hhmm <= end:
                return True
        else:
            # Overnight schedule (e.g. 22:00 -> 06:00)
            if hhmm >= start or hhmm <= end:
                return True
    return False
