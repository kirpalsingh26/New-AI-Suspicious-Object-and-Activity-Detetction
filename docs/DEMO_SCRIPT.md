# Demo Script (For Teacher Presentation)

Use **toy/replica objects** and **staged actions with consenting participants**.

1. **Start everything with one command:**
   ```bash
   ./scripts/start.sh
   ```
   Open `http://localhost:5173`. Sign in with `admin` and the password from `.env`.

2. **Show honest Model Performance page:**
   - Point out `detector`, `tracker`, `pose`, `hands`, `face` are `ready` using real pretrained weights.
   - Point out `weapons` honestly shows `proxy` (COCO knife/scissors/baseball bat until custom 7-class weights are trained) and `anomaly` shows `unavailable` until trained on normal sequences.

3. **Live Surveillance (Milestone 1 & 4 & 5):**
   - Click **Add Camera** -> Webcam (`0`) **or** **Upload Video** with a short clip.
   - Toggle overlays: boxes, IDs, skeleton, hands, zones, trails, and **blur faces** (privacy demo).
   - Walk in front of camera to show stable ByteTrack ID, pose skeleton, hand landmarks, and head direction (no identity/emotion!).

4. **Restricted Zone & Alert (Milestone 2 & 3):**
   - Open **Restricted Zones**, click 4 corners on the camera frame, name it `Demo Zone`, save.
   - Step inside for >1 second -> an `intrusion` alert fires once (deduplicated by cooldown).
   - Open **Incidents** -> inspect snapshot, wait ~10s and play the **H.264 MP4 evidence clip**, verify the SHA-256 hash and rule explanation JSON.
   - Mark the alert **Verified** or **False Alarm** and note how the status + audit log update.

5. **Sensor Fusion (Milestone 7):**
   - Open **Hardware** -> click **Trigger Simulated PIR Event** (clearly badged `SIMULATED`).
   - Show the reading logged and explain how a real ESP32 posts to `/api/sensors/ingest` with `X-Device-Key`.

6. **Analytics & Settings (Milestone 8):**
   - Open **Analytics** to show real daily trend, event breakdown, false-alert rate, and movement heatmap.
   - Open **Settings** to change a threshold (persisted to `config/settings.yaml`) and view the **Audit Log**.
