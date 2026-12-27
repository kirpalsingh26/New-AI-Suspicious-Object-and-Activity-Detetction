# TODO For Me (Manual Items Needed Later)

Because this project was built in one-run mode without blocking on external downloads, accounts, or physical hardware, the following items are ready for you to plug in:

1. **Weapon dataset download & training (Milestone 5 full upgrade):**
   - Download a licensed YOLO-format weapon dataset (`handgun`, `long gun`, `knife`, `scissors`, `bat`, `stick or rod`, `axe`) plus hard negatives (`phone`, `pen`, `umbrella`, `bottle`, `tool`, `toy`) from Roboflow Universe (ensure frames from one video stay in the same split!).
   - Train locally on M4 Pro MPS:
     ```bash
     .venv/bin/python ml/train/train_weapon_yolo.py --data path/to/data.yaml --device mps
     ```
     Or use `ml/train/colab_training.ipynb` on Colab GPU and place weights at `ml/models/weapon_detector.pt`.

2. **Violence / abandoned-object datasets & evaluation:**
   - Download RWF-2000 / UCF-Crime (violence) and ABODA / PETS 2006 (abandoned object) if you want to train a dedicated clip classifier (`ml/models/violence_model.pt`).
   - Run `ml/evaluate/evaluate_system.py --video your_clip.mp4 --weapon-data path/to/data.yaml` to produce real precision/recall/F1/mAP and FPS numbers.

3. **Record normal surveillance sequences for LSTM Autoencoder:**
   - Export normal camera feature rows (`person_count,mean_speed,max_speed,weapon_count,raised_hands_count`) to CSV and run:
     ```bash
     .venv/bin/python ml/train/train_anomaly_lstm.py --csv data/normal_features.csv
     ```

4. **Physical ESP32 hardware (optional):**
   - Wire HC-SR501 PIR, HC-SR04 ultrasonic (with 5V→3.3V divider on ECHO!), buzzer, and LED per `firmware/esp32/WIRING.md`.
   - Flash `firmware/esp32/sentinel_node.ino` with your Wi-Fi credentials, Mac LAN IP, and `ESP32_DEVICE_KEY` from `.env`.

5. **Real webcam & staged normal/positive test videos:**
   - Test with your Mac webcam (source `0`) and consenting staged videos (toy/replica objects only) and record real false alarms per hour.
   - Run a 1-hour soak test while watching memory usage before final grading.

6. **Change default dev passwords in `.env`:**
   - Before deploying anywhere beyond localhost, change `SECRET_KEY`, `ADMIN_PASSWORD`, `OPERATOR_PASSWORD`, `VIEWER_PASSWORD`, and `ESP32_DEVICE_KEY`.
