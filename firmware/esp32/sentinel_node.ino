/*
 * SentinelAI Smart Surveillance — ESP32 Sensor Node Firmware
 * Hardware: ESP32 DevKit v1 + HC-SR501 PIR + HC-SR04 Ultrasonic + Active Buzzer + Status LED
 * Sends JSON readings via authenticated HTTP POST (X-Device-Key header) to FastAPI backend.
 */

#include <WiFi.h>
#include <HTTPClient.h>

// ---- Configure before flashing ----
const char* WIFI_SSID     = "YOUR_WIFI_SSID";
const char* WIFI_PASSWORD = "YOUR_WIFI_PASSWORD";
const char* SERVER_URL    = "http://192.168.1.100:8000/api/sensors/ingest";
const char* DEVICE_KEY    = "dev-esp32-key-change-me"; // must match .env ESP32_DEVICE_KEY
const char* DEVICE_ID     = "esp32-node-01";
const char* ZONE_NAME     = "entry";
const int   CAMERA_ID     = 1;

// ---- Pin assignments ----
const int PIN_PIR    = 27;
const int PIN_TRIG   = 25;
const int PIN_ECHO   = 26; // Use voltage divider (5V -> 3.3V) on ECHO pin!
const int PIN_BUZZER = 32;
const int PIN_LED    = 33;

const float ALERT_DISTANCE_CM = 120.0;
const unsigned long SEND_INTERVAL_MS = 2000;
unsigned long lastSend = 0;

float readUltrasonicCm() {
  digitalWrite(PIN_TRIG, LOW);
  delayMicroseconds(2);
  digitalWrite(PIN_TRIG, HIGH);
  delayMicroseconds(10);
  digitalWrite(PIN_TRIG, LOW);
  long duration = pulseIn(PIN_ECHO, HIGH, 30000); // 30ms timeout
  if (duration == 0) return -1.0;
  return duration * 0.0343 / 2.0;
}

void setup() {
  Serial.begin(115200);
  pinMode(PIN_PIR, INPUT);
  pinMode(PIN_TRIG, OUTPUT);
  pinMode(PIN_ECHO, INPUT);
  pinMode(PIN_BUZZER, OUTPUT);
  pinMode(PIN_LED, OUTPUT);

  WiFi.begin(WIFI_SSID, WIFI_PASSWORD);
  Serial.print("Connecting to WiFi");
  while (WiFi.status() != WL_CONNECTED) {
    delay(500);
    Serial.print(".");
  }
  Serial.println("\nConnected! IP: " + WiFi.localIP().toString());
}

void loop() {
  int pirState = digitalRead(PIN_PIR);
  float distCm = readUltrasonicCm();
  bool motion = (pirState == HIGH);
  bool closeObj = (distCm > 0 && distCm < ALERT_DISTANCE_CM);

  // Local LED/buzzer feedback
  digitalWrite(PIN_LED, (motion || closeObj) ? HIGH : LOW);
  digitalWrite(PIN_BUZZER, (motion && closeObj) ? HIGH : LOW);

  unsigned long now = millis();
  if (now - lastSend >= SEND_INTERVAL_MS || motion) {
    lastSend = now;
    if (WiFi.status() == WL_CONNECTED) {
      HTTPClient http;
      http.begin(SERVER_URL);
      http.addHeader("Content-Type", "application/json");
      http.addHeader("X-Device-Key", DEVICE_KEY);

      String payload = "{";
      payload += "\"device_id\":\"" + String(DEVICE_ID) + "\",";
      payload += "\"zone_name\":\"" + String(ZONE_NAME) + "\",";
      payload += "\"camera_id\":" + String(CAMERA_ID) + ",";
      payload += "\"motion_detected\":" + String(motion ? "true" : "false");
      if (distCm > 0) {
        payload += ",\"distance_cm\":" + String(distCm, 1);
      }
      payload += ",\"is_simulated\":false}";

      int code = http.POST(payload);
      Serial.printf("POST %d | PIR=%d dist=%.1fcm\n", code, motion, distCm);
      http.end();
    }
  }
  delay(200);
}
