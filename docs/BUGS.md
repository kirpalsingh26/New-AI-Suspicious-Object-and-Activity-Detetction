# QA Bug Audit Report

Audit run date: 2026-12-28 (IST)
Checks executed:
- Backend pytest: **`62 passed, 1 skipped`** (`test_real_gemini_smoke_call` skipped)
- Frontend `tsc -b && vite build`: **PASS** (`702 ms`)
- Frontend `npm test` (Vitest): **1 failed, 1 passed** (reproduced `BUG-01`)
- Live server check: `http://127.0.0.1:8000/api/health` → `ok`, `http://localhost:5173/` → `HTTP 200`
- Browser UI walkthrough: **Blocked** (`DevToolsActivePort` missing — enable `chrome://inspect/#remote-debugging` in Chrome to allow automated browser clicking/screenshots)

## Confirmed Open Bugs

| ID | Severity | Area | Steps to Reproduce | Root Cause |
|---|---|---|---|---|
| **BUG-01** | **High** | `frontend/src/components/ui/Modal.tsx` | Run `cd frontend && npm test`. Open modal, focus close button, press `Shift+Tab`. | Focus trap filters with `element.offsetParent !== null`, which returns `false` in jsdom and for `position: fixed` contexts — leaving `focusable=[]` and sending focus to the modal wrapper div. |
| **BUG-02** | **Medium** | `backend/app/api/routes_cameras.py` (`camera_mjpeg_stream`) | Open `/api/cameras/{id}/stream`, then disable/delete that camera. | Generator loops `while True` forever without checking whether `pipeline_manager.pipelines.get(camera_id) is p` or `p._stop.is_set()`, leaking stream generator threads. |
| **BUG-03** | **Medium** | `backend/app/api/routes_sensors.py` (`register_sensor`) | `POST /api/sensors` with `device_id="test-esp32-99"` and `is_simulated=false`. | `register_sensor` stores `payload.is_simulated` directly without calling `is_test_or_simulated_device(payload.device_id)`. |
| **BUG-04** | **Medium** | `frontend/src/{pages,components}/*.tsx` | Open Main, Incidents, Anomalies, Settings, or InlineSurveillanceReport outside IST timezone. | 5 files still call `new Date(...).toLocaleString()` / `toLocaleTimeString()` instead of explicit `Asia/Kolkata` IST formatting (`HardwarePage.tsx` uses IST). |
| **BUG-05** | **Low** | `backend/app/vision/sources/capture.py` (`_open_capture`) | Start webcam with wrong index or missing macOS camera permission. | Emits generic `"Failed to open source: 0"` instead of actionable webcam permission/connection guidance. |
| **BUG-06** | **Low** | `backend/app/events/alerts/manager.py` (`process_event`) | Resolve/mark a `weapon_held` alert `false_alarm`, then detect the same class+track again. | Upsert query matches closed alerts without filtering `status == "open"` / respecting cooldown after close, silently overwriting historical reviewed alerts. |

## Known Issues Status (Pre-Fix Audit)
1. Modal typing focus & centering: Typing focus fixed by `onCloseRef`; **Tab trap failing → BUG-01**.
2. Webcam start/show/stop/errors: Works; **error message → BUG-05**, **stream stop leak → BUG-02**.
3. A–B loop down to 1 frame: **Verified working** (`3/3` passing in `tests/test_ab_loop.py`).
4. Gun detected as `"cell phone"`: **Partly fixed** (override code + `weapons.pt` active; close-up dark pistol `618899fe` & black sleeve `9bb3de25` remain weak pending training on `Dataset/weapons_rf_clean/`).
5. One object reported as both gun and knife: **Verified fixed** (`test_weapon_hand_crops.py` + `test_weapon_alert_upsert.py` passing).
6. Report below video, no images, no duplicate loop events: **Verified working** (`InlineSurveillanceReport.tsx`, `test_reports.py`).
7. No snapshot images saved from live cameras: **Verified working** (`AlertManager` checks `source_type == "file"`, `test_snapshot_policy.py`).
8. Hardware diagram overlaps & connections: **Rebuilt** (`viewBox="0 0 1200 720"`, `0` static overlaps; live screenshot blocked on Chrome remote debugging).
9. Test data labelled "Real hardware" & IST times: `HardwarePage.tsx` OK; **`POST /api/sensors` → BUG-03**, **other pages → BUG-04**.
10. `"pushing"` missing from disabled action classes: **Already fixed** (`config/settings.yaml`, `recognizer.py`, `docs/ACTION_DATA_NEEDED.md`).
