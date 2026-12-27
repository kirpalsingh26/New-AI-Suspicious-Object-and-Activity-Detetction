# SentinelAI v1.0 — 5-Minute Teacher Demo Script

**Start command (from project root):**
```bash
./scripts/start.sh
```
Open **http://localhost:5173** and sign in with the admin credentials from `.env`.

---

### 0:00 – 0:45 | Overview & Honest System Status
- Open **Overview** (`MainPage`). Point out the 4 live metrics, IST (`Asia/Kolkata`) timestamps, and calm light control-room UI.
- Open **Model Performance**. Be upfront about what is **ready** (`yolo11n`, `yolo11n-pose`, MediaPipe Hands/Face, `weapons_retrained.pt`), what is **optional** (Gemini verifier — off by default), and what is **not trained / unavailable** (multi-class `PoseWeaponGRU` actions, LSTM anomaly autoencoder).

### 0:45 – 2:00 | Live Surveillance — Video Upload, One Weapon per Person & A-B Loop
- Open **Live Surveillance** → click **Upload video** and select a sample clip (e.g. `Video-42592.mp4`).
- Point out:
  - Bounding boxes, track IDs, pose skeleton, hand landmarks, and overlay toggles.
  - **One weapon per person:** even if stray frames misclassify a gun as a knife, the system sums confidence votes across the whole video and shows **one winning label (`Gun`)** across the video box, Possible weapons, alerts, report, PDF, and CSV (losing labels stay strictly inside the collapsible *Raw weapon boxes* debug section).
  - **A-B Loop & Controls:** press `I`/`O` (or **Set Start** / **Set End**), toggle **Loop**, test `0.25x` slow motion and zoom/pan. Looping never creates duplicate alerts.

### 2:00 – 3:00 | 4-Pass Deep Analysis & Inline Report
- On the uploaded video, click **Deep Analysis**. Explain the 4 passes:
  1. Every frame scanned locally at `imgsz=960` + hand crops + `shot_detector.py` (no skipping).
  2. Key-moment consecutive frame bursts kept strictly in memory (no images saved to disk).
  3. Optional blind Gemini review (if API reachable; gracefully reports `"AI review unavailable"` on timeout/offline).
  4. Single final verdict per object + clickable evidence timeline (e.g., possible shots at `00:07.2` and `00:09.0`).
- Scroll down to the **full-width text-only Surveillance Report** and download **CSV** and **PDF** (note zero images in reports).

### 3:00 – 3:45 | Photo Upload & Validation
- Click **Upload photo** → upload a JPG/PNG/WEBP image. Show that **video-only controls automatically hide**, leaving the annotated photo, detections, and simple **Photo Report**.
- Try uploading a `.heic` or `.txt` file to show clear, actionable validation errors (plus React `ErrorBoundary` prevents blank white screens).
- Click **Clear photo** to return to live/video view.

### 3:45 – 4:30 | Incidents, Zones & Hardware
- Open **Restricted Zones** (polygon drawing + active schedules).
- Open **Incidents**: show evidence clip + SHA-256 hash, **snapshot policy** (snapshots saved for uploaded videos only, *never* for live cameras), and operator review (`verified` / `false_alarm` / `unresolved`).
- Open **Hardware**: show the interactive ESP32 block diagram (**Play demo flow**), noting test devices are honestly labelled **Simulated** (`is_simulated=true`) until physical PIR/ultrasonic/buzzer/LED hardware is connected.

### 4:30 – 5:00 | Wrap-Up & Key Engineering Principles
- Recap honest limitations (`scissors`/`stick_rod` weak weapon classes, untrained multi-class action model, simulated sensors, Gemini transient availability).
- Confirm privacy & security: `.env` is git-ignored with zero API keys committed, no face identity recognition, no emotion/gender/race/intent inference.
