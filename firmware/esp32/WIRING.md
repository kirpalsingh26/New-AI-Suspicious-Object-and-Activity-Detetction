# ESP32 Wiring Diagram — SentinelAI Sensor Node

```text
+-----------------------------------+
|         ESP32 DevKit v1           |
|                                   |
|  VIN (5V) ------------------------+---> HC-SR501 PIR VCC
|                                   +---> HC-SR04 Ultrasonic VCC
|  GND -----------------------------+---> PIR GND / HC-SR04 GND / Buzzer (-) / LED (-)
|                                   |
|  GPIO 27 (IN)  <------------------+--- PIR OUT (3.3V logic)
|  GPIO 25 (OUT) -------------------+---> HC-SR04 TRIG
|  GPIO 26 (IN)  <---[1kΩ / 2kΩ]----+--- HC-SR04 ECHO (5V -> 3.3V voltage divider!)
|  GPIO 32 (OUT) -------------------+---> Active Buzzer (+)
|  GPIO 33 (OUT) ---[220Ω resistor]-+---> LED (+) Anode
+-----------------------------------+
```

> **Safety Note:** HC-SR04 `ECHO` outputs 5 V. Always pass it through a voltage divider (e.g. 1 kΩ top, 2 kΩ to GND) so GPIO 26 receives ~3.3 V.

## Flashing Steps
1. Install **Arduino IDE 2.x** and the **ESP32 by Espressif Systems** board package.
2. Open `firmware/esp32/sentinel_node.ino`.
3. Update `WIFI_SSID`, `WIFI_PASSWORD`, `SERVER_URL` (your Mac's LAN IP), `DEVICE_KEY` (must match `ESP32_DEVICE_KEY` in `.env`), `ZONE_NAME`, and `CAMERA_ID`.
4. Select board **ESP32 Dev Module** and upload.
5. Verify readings appear on the **Hardware** dashboard page tagged **REAL HARDWARE**.
