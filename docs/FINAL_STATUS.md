# SentinelAI v1.0 — Final Status Report

Generated: 2026-12-28 (commit tag `v1.0`).
Every status below is backed by real automated tests, live API checks, or real video/dataset runs. No invented metrics.

## 1. Automated Verification Summary

| Suite | Result | Notes |
|---|---|---|
| Backend pytest (`tests/`) | **75 passed, 0 failed** (excl. live network Gemini smoke test) | After fixing 2 regressions (`reports.py` severity preservation, `test_snapshot_policy.py` leftover disk file check) |
| Frontend Vitest (`frontend/`) | **4 test files, 6 passed, 0 failed** | `time.test.ts`, `Modal.test.tsx`, `ErrorBoundary.test.tsx`, `LiveSurveillancePage.photo.test.tsx` |
| Frontend TypeScript & Vite build | **Pass** (`tsc --noEmit && tsc -b && vite build`, `735 ms`) | Zero errors |
| Live backend API smoke check | **All core routes `200 OK`** (`36` routes in `/openapi.json`) | `/api/health`, `/api/auth/login`, `/api/dashboard/summary`, `/api/cameras`, `/api/zones`, `/api/incidents`, `/api/analytics`, `/api/models`, `/api/sensors`, `/api/settings`, `/api/cameras/analyze-photo`, `/api/cameras/{id}/deep-analysis` |
| Security / `.env` audit | **Pass** | `.gitignore:3:.env`, `env_tracked=0`, `env_in_history=0`, `0` hardcoded API key matches in git repo |

## 2. Page-by-Page & Feature Status

| Page / Feature | Status | How Verified | Notes |
|---|---|---|---|
| **Login & Role Auth (admin/operator/viewer)** | working | `test_api_and_e2e.py`, live `POST /api/auth/login` | JWT auth, hashed passwords, protected routes |
| **Overview (`MainPage`)** | working | Live `GET /api/dashboard/summary`, Vite build | 4 key metrics, recent status cards, calm warm light theme |
| **Live Surveillance — Webcam / RTSP / Uploaded Video** | working | `test_milestone1_tracking.py`, `test_qa_fixes.py`, live server | MJPEG stream stops cleanly when camera stops/deleted; clear webcam error messages; optional face blur |
| **Live Surveillance — Aerial (drone) mode** | working | `test_aerial_mode.py` | Per-camera toggle using VisDrone weights; CCTV/webcam detector untouched |
| **Live Surveillance — Photo Upload** | working | `test_photo_upload.py` (3/3), `LiveSurveillancePage.photo.test.tsx` (2/2) | Dedicated photo-only view hiding video controls; HEIC/corrupt/empty/20 MB/40 MP validation; text-only Photo Report |
| **Live Surveillance — ErrorBoundary** | working | `ErrorBoundary.test.tsx` (1/1) | Shows error message + `Try again` instead of blank white screen |
| **Live Surveillance — A-B Loop, Timeline, Zoom/Pan, Speed** | working | `test_ab_loop.py` (3/3) | Supports 1-frame hold, 0.1 s, 5 s ranges; 0.1x–1x speed; up to 4x zoom/pan; no duplicate alerts on replay |
| **Live Surveillance — Inline Report, PDF & CSV** | working | `test_reports.py`, `test_weapon_grouping.py` (8/8) | Full-width text-only report below video; zero images saved; grouped single winner per person; PDF & CSV exports |
| **Live Surveillance — Deep Analysis (4-pass)** | working | `test_deep_analysis.py` (4/4), live end-to-end on `Video-42592.mp4` (`469/469` frames, `105.2s`) | `imgsz=960` + hand crops + `shot_detector.py` + blind Gemini + in-memory evidence thumbnails (`7.23s` & `9.00s` shots detected) |
| **One Weapon per Person Consolidation** | working | `test_weapon_grouping.py` (8/8), offline 3-model comparison on `Video-42592.mp4` | Confidence-weighted sum (`Gun`, `Knife`, or `Weapon - needs review`); 3s live hysteresis; 10-frame dual-hand rule; replay-safe; losing label only in raw debug list |
| **Weapon Detector (`weapons_retrained.pt` active / `weapons_v2.pt` evaluated)** | partial | `docs/weapons_eval_v2.json` (`950`-img untouched test split), `Video-42592.mp4` | `weapons_v2.pt` overall `mAP@50 = 0.551` (`handgun 0.774`, `long_gun 0.776`, `bat 0.644`, `knife 0.528`, `axe 0.405`, `scissors 0.181` weak); `weapons_retrained.pt` active because it scored `Gun 14.41 vs Knife 1.92` on `Video-42592.mp4`. `stick_rod` has `0` training images. |
| **Gemini Second-Stage Verifier** | partial | `test_deep_analysis.py`, mocked unit tests | Backend `google-genai` SDK integrated with face blur, daily cap, cooldown, structured JSON, and graceful fallback. Live Google API calls experienced transient `503`/`504`/timeouts during testing; UI honestly shows `"AI review unavailable"`. |
| **Activity Monitoring (pose, hands, face)** | working | `test_evidence_and_e2e_video.py`, `test_rules_all.py` | Pose/hands/face on person crops; small/blurred faces report `"not visible"`; no identity/emotion/gender/race inference |
| **Action Classification (`punching`, `slapping`, `kicking`, `pushing`, `stabbing`, `shooting_pose`)** | not working (untrained) | `test_gun_override_and_actions.py`, `config/settings.yaml` | `PoseWeaponGRU` architecture implemented; all classes disabled (`enabled_classes: []`) because labelled multi-class action clips are not yet provided |
| **Anomalies (LSTM Autoencoder)** | partial (untrained) | `test_evidence_and_e2e_video.py` | Interface and adaptive operator threshold logic implemented; honestly reports `"unavailable"` until trained on real site baseline sequences |
| **Restricted Zones & Schedules** | working | `test_rules_all.py`, live `GET /api/zones` | Polygon editor, schedules, intrusion/loitering rules |
| **Incidents & Evidence** | working | `test_evidence_and_e2e_video.py`, `test_snapshot_policy.py` | H.264 clip + SHA-256 hash; snapshots saved only for uploaded videos, never for live cameras; review status workflow (`verified` / `false_alarm` / `unresolved`) |
| **Hardware (ESP32 Diagram + Sensor Fusion)** | partial (simulated) | `test_qa_fixes.py`, live `GET /api/sensors` | Interactive SVG schematic & Real Hardware tab; test/sim devices auto-labelled `is_simulated=true`; real ESP32 hardware requires physical wiring (`firmware/esp32/`) |
| **Analytics** | working | Live `GET /api/analytics` | Real stored DB counts, severity trends, heatmap, false-alert rate |
| **Model Performance** | working | Live `GET /api/models` | Real status (`ready` / `proxy` / `unavailable`) and metrics |
| **Settings** | working | Live `GET /api/settings` | Editable thresholds, schedules, model paths, Gemini verifier toggle |

## 3. Honest Known Limitations
1. **No physical ESP32 connected:** Hardware readings are simulated (`is_simulated=true`) until physical PIR/ultrasonic/buzzer/LED sensors are wired.
2. **Weapon model domain gap:** `weapons_v2.pt` performs strongly on the held-out Roboflow CC BY 4.0 test set (`handgun mAP@50 = 0.774`, `long_gun mAP@50 = 0.776`) but confused a dark close-up pistol clip (`Video-42592.mp4`) with `Knife`. `weapons_retrained.pt` is active for demo reliability; `weapons_v2.pt` is preserved on disk. `scissors` (`25` train instances) and `stick_rod` (`0` images) need more labelled data.
3. **Multi-class action model untrained:** `punching`, `slapping`, `kicking`, `pushing`, `stabbing`, and `shooting_pose` are disabled in config and marked `"not trained"` until labelled clips are supplied.
4. **LSTM anomaly autoencoder untrained:** Marked `"unavailable"` until normal-activity training sequences are recorded.
5. **Gemini API availability:** Remote calls depend on internet access and Google API uptime; timeouts/rate limits fall back honestly to `"AI review unavailable"`.
6. **Browser automation note:** Chrome remote debugging (`DevToolsActivePort`) was unavailable during the final pass, so UI checks were performed via Vitest/jsdom, `tsc -b`, `vite build`, and live API/proxy smoke tests.
7. **Timestamps & identity:** Dashboard timestamps display in explicit IST (`Asia/Kolkata`). Tracked IDs are not guaranteed unique people. Face analysis performs no identity recognition or intent inference.
