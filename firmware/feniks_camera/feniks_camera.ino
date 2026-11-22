/*
 * FENIKS - wildfire detection camera node
 * Board: AI-Thinker ESP32-CAM (OV2640 or OV3660)
 *
 * Every UPLOAD_INTERVAL_MS the camera takes a photo and sends it to the
 * FENIKS backend with an HTTP POST. The backend runs the fire/smoke
 * detection and answers with commands for the camera (pan angle, flash,
 * upload interval, resolution), so the camera never needs to accept
 * incoming connections. The same design works over 4G later.
 *
 * Arduino IDE settings:
 *   Board:            AI Thinker ESP32-CAM
 *   Partition Scheme: Minimal SPIFFS (1.9MB APP with OTA/128KB SPIFFS)
 *
 * Before compiling: copy config.example.h to config.h and fill it in.
 *
 * Wiring:
 *   Servo signal -> IO13, servo + -> 5V, servo - -> GND
 *   (1500 uF capacitor on the 5V rail recommended - see README)
 */

#if __has_include("config.h")
#include "config.h"
#else
#error "Missing config.h - copy config.example.h to config.h and fill in your WiFi and backend settings."
#endif

#include "esp_camera.h"
#include <WiFi.h>
#include <HTTPClient.h>
#include <ArduinoOTA.h>
#include "driver/ledc.h"
#include "soc/soc.h"
#include "soc/rtc_cntl_reg.h"

#define FW_VERSION "1.0.0"

// ---------- Servo settings ----------
#define SERVO_PIN          13
#define SERVO_MIN_US      500    // pulse width at 0 degrees
#define SERVO_MAX_US     2500    // pulse width at 180 degrees
#define SERVO_MIN_ANGLE    45    // 45 degrees left of center
#define SERVO_MAX_ANGLE   135    // 45 degrees right of center
#define SERVO_START_ANGLE  90
#define SERVO_INVERT     true    // flips direction so left/right match the camera
#define SERVO_SPEED_DEG_S  60    // movement speed in degrees per second
#define SERVO_RELEASE_MS    0    // 0 = always hold position

// The camera uses LEDC timer 0 / channel 0 for its clock,
// so the servo gets its own timer and channel.
#define SERVO_LEDC_MODE    LEDC_LOW_SPEED_MODE
#define SERVO_LEDC_TIMER   LEDC_TIMER_2
#define SERVO_LEDC_CHANNEL LEDC_CHANNEL_4
#define SERVO_LEDC_RES     LEDC_TIMER_14_BIT
#define SERVO_FREQ_HZ      50
#define SERVO_PERIOD_US    20000

// ---------- AI-Thinker ESP32-CAM pin map ----------
#define PWDN_GPIO_NUM     32
#define RESET_GPIO_NUM    -1
#define XCLK_GPIO_NUM      0
#define SIOD_GPIO_NUM     26
#define SIOC_GPIO_NUM     27
#define Y9_GPIO_NUM       35
#define Y8_GPIO_NUM       34
#define Y7_GPIO_NUM       39
#define Y6_GPIO_NUM       36
#define Y5_GPIO_NUM       21
#define Y4_GPIO_NUM       19
#define Y3_GPIO_NUM       18
#define Y2_GPIO_NUM        5
#define VSYNC_GPIO_NUM    25
#define HREF_GPIO_NUM     23
#define PCLK_GPIO_NUM     22
#define FLASH_LED_PIN      4
#define STATUS_LED_PIN    33     // small red LED on the back, active LOW

// ---------- State ----------
volatile float servoPos    = SERVO_START_ANGLE;
volatile int   servoTarget = SERVO_START_ANGLE;

unsigned long uploadInterval = UPLOAD_INTERVAL_MS;
unsigned long lastUpload = 0;
bool flashOn = false;
bool otaInProgress = false;
int  currentFramesize = -1;
int  currentQuality = -1;
unsigned long framesSent = 0;
unsigned long framesFailed = 0;

// =====================================================================
//  Servo (smooth movement in a background task)
// =====================================================================
void servoOutput(float angle) {
  float physical = SERVO_INVERT ? 180.0f - angle : angle;
  float us = SERVO_MIN_US + (SERVO_MAX_US - SERVO_MIN_US) * physical / 180.0f;
  uint32_t duty = (uint32_t)(us * ((1 << SERVO_LEDC_RES) - 1) / SERVO_PERIOD_US);
  ledc_set_duty(SERVO_LEDC_MODE, SERVO_LEDC_CHANNEL, duty);
  ledc_update_duty(SERVO_LEDC_MODE, SERVO_LEDC_CHANNEL);
}

void servoRelease() {
  ledc_set_duty(SERVO_LEDC_MODE, SERVO_LEDC_CHANNEL, 0);
  ledc_update_duty(SERVO_LEDC_MODE, SERVO_LEDC_CHANNEL);
}

void servoSetTarget(int angle) {
  servoTarget = constrain(angle, SERVO_MIN_ANGLE, SERVO_MAX_ANGLE);
}

void servoTask(void*) {
  const int tickMs = 20;
  const float stepPerTick = SERVO_SPEED_DEG_S * tickMs / 1000.0f;
  bool active = true;
  unsigned long arrivedAt = millis();

  servoOutput(servoPos);
  while (true) {
    float pos = servoPos;
    float target = servoTarget;
    if (pos != target) {
      float diff = target - pos;
      pos = (fabsf(diff) <= stepPerTick) ? target : pos + (diff > 0 ? stepPerTick : -stepPerTick);
      servoPos = pos;
      servoOutput(pos);
      active = true;
      arrivedAt = millis();
    } else if (active && SERVO_RELEASE_MS > 0 && millis() - arrivedAt > SERVO_RELEASE_MS) {
      servoRelease();
      active = false;
    }
    vTaskDelay(pdMS_TO_TICKS(tickMs));
  }
}

void servoInit() {
  ledc_timer_config_t timer = {};
  timer.speed_mode      = SERVO_LEDC_MODE;
  timer.duty_resolution = SERVO_LEDC_RES;
  timer.timer_num       = SERVO_LEDC_TIMER;
  timer.freq_hz         = SERVO_FREQ_HZ;
  timer.clk_cfg         = LEDC_AUTO_CLK;
  ledc_timer_config(&timer);

  ledc_channel_config_t ch = {};
  ch.gpio_num   = SERVO_PIN;
  ch.speed_mode = SERVO_LEDC_MODE;
  ch.channel    = SERVO_LEDC_CHANNEL;
  ch.intr_type  = LEDC_INTR_DISABLE;
  ch.timer_sel  = SERVO_LEDC_TIMER;
  ch.duty       = 0;
  ch.hpoint     = 0;
  ledc_channel_config(&ch);

  xTaskCreate(servoTask, "servo", 2048, NULL, 2, NULL);
}

// =====================================================================
//  Camera
// =====================================================================
bool initCamera() {
  camera_config_t config = {};
  config.ledc_channel = LEDC_CHANNEL_0;
  config.ledc_timer   = LEDC_TIMER_0;
  config.pin_d0       = Y2_GPIO_NUM;
  config.pin_d1       = Y3_GPIO_NUM;
  config.pin_d2       = Y4_GPIO_NUM;
  config.pin_d3       = Y5_GPIO_NUM;
  config.pin_d4       = Y6_GPIO_NUM;
  config.pin_d5       = Y7_GPIO_NUM;
  config.pin_d6       = Y8_GPIO_NUM;
  config.pin_d7       = Y9_GPIO_NUM;
  config.pin_xclk     = XCLK_GPIO_NUM;
  config.pin_pclk     = PCLK_GPIO_NUM;
  config.pin_vsync    = VSYNC_GPIO_NUM;
  config.pin_href     = HREF_GPIO_NUM;
  config.pin_sccb_sda = SIOD_GPIO_NUM;
  config.pin_sccb_scl = SIOC_GPIO_NUM;
  config.pin_pwdn     = PWDN_GPIO_NUM;
  config.pin_reset    = RESET_GPIO_NUM;
  config.xclk_freq_hz = 20000000;
  config.pixel_format = PIXFORMAT_JPEG;
  // Two buffers + GRAB_LATEST: every photo is fresh, not one taken a second ago.
  config.grab_mode    = CAMERA_GRAB_LATEST;

  if (psramFound()) {
    config.frame_size   = FRAMESIZE_VGA;
    config.jpeg_quality = 12;
    config.fb_count     = 2;
    config.fb_location  = CAMERA_FB_IN_PSRAM;
  } else {
    config.frame_size   = FRAMESIZE_QVGA;
    config.jpeg_quality = 15;
    config.fb_count     = 1;
    config.fb_location  = CAMERA_FB_IN_DRAM;
  }

  esp_err_t err = esp_camera_init(&config);
  if (err != ESP_OK) {
    Serial.printf("Camera init failed: 0x%x\n", err);
    return false;
  }

  sensor_t* s = esp_camera_sensor_get();

  // Automatic exposure/gain/white balance so the image adapts from bright
  // daylight to dusk. Each call is guarded because not every sensor
  // implements every setting.
  if (s->set_exposure_ctrl) s->set_exposure_ctrl(s, 1);   // auto exposure
  if (s->set_aec2)          s->set_aec2(s, 1);            // extended exposure for low light
  if (s->set_ae_level)      s->set_ae_level(s, 0);
  if (s->set_gain_ctrl)     s->set_gain_ctrl(s, 1);       // auto gain
  if (s->set_gainceiling)   s->set_gainceiling(s, GAINCEILING_16X);
  if (s->set_whitebal)      s->set_whitebal(s, 1);        // auto white balance
  if (s->set_awb_gain)      s->set_awb_gain(s, 1);
  if (s->set_bpc)           s->set_bpc(s, 1);             // fix bad pixels (night noise)
  if (s->set_wpc)           s->set_wpc(s, 1);
  if (s->set_raw_gma)       s->set_raw_gma(s, 1);
  if (s->set_lenc)          s->set_lenc(s, 1);            // lens shading correction

  if (s->id.PID == OV3660_PID) {
    s->set_vflip(s, 1);
    s->set_brightness(s, 1);
    s->set_saturation(s, -2);
    Serial.println("Sensor: OV3660");
  } else {
    Serial.printf("Sensor PID: 0x%x\n", s->id.PID);
  }
  // If the image is mirrored, uncomment:
  // s->set_hmirror(s, 1);

  sensor_t* st = esp_camera_sensor_get();
  currentFramesize = st->status.framesize;
  currentQuality = st->status.quality;
  return true;
}

// =====================================================================
//  Commands from the backend
//  The backend answers each upload with simple "key=value" lines:
//    pan=90
//    flash=0
//    interval=1000
//    framesize=8
//    quality=12
// =====================================================================
int readValue(const String& body, const char* key, int fallback) {
  String k = String(key) + "=";
  int start = 0;
  while (start < (int)body.length()) {
    int end = body.indexOf('\n', start);
    if (end < 0) end = body.length();
    String line = body.substring(start, end);
    line.trim();
    if (line.startsWith(k)) return line.substring(k.length()).toInt();
    start = end + 1;
  }
  return fallback;
}

void applyCommands(const String& body) {
  int pan = readValue(body, "pan", -1);
  if (pan >= 0) servoSetTarget(pan);

  int flash = readValue(body, "flash", -1);
  if (flash >= 0 && (flash == 1) != flashOn) {
    flashOn = (flash == 1);
    digitalWrite(FLASH_LED_PIN, flashOn ? HIGH : LOW);
  }

  int interval = readValue(body, "interval", -1);
  if (interval >= 200 && interval <= 60000) uploadInterval = interval;

  sensor_t* s = esp_camera_sensor_get();
  int framesize = readValue(body, "framesize", -1);
  if (framesize >= 0 && framesize <= FRAMESIZE_UXGA && framesize != currentFramesize) {
    s->set_framesize(s, (framesize_t)framesize);
    currentFramesize = framesize;
    Serial.printf("Frame size -> %d\n", framesize);
  }
  int quality = readValue(body, "quality", -1);
  if (quality >= 4 && quality <= 63 && quality != currentQuality) {
    s->set_quality(s, quality);
    currentQuality = quality;
  }
}

// =====================================================================
//  Upload one photo
// =====================================================================
void uploadFrame() {
  camera_fb_t* fb = esp_camera_fb_get();
  if (!fb) {
    Serial.println("Capture failed");
    framesFailed++;
    return;
  }

  WiFiClient client;
  HTTPClient http;
  String url = String("http://") + BACKEND_HOST + ":" + BACKEND_PORT +
               "/api/cameras/" + CAMERA_ID + "/frame";
  http.begin(client, url);
  http.setTimeout(5000);
  http.addHeader("Content-Type", "image/jpeg");
  http.addHeader("X-RSSI", String(WiFi.RSSI()));
  http.addHeader("X-Pan", String((int)lroundf(servoPos)));
  http.addHeader("X-Flash", flashOn ? "1" : "0");
  http.addHeader("X-Uptime", String(millis() / 1000));
  http.addHeader("X-Free-Heap", String(ESP.getFreeHeap()));
  http.addHeader("X-Firmware", FW_VERSION);
  http.addHeader("X-Frames-Failed", String(framesFailed));

  int code = http.POST(fb->buf, fb->len);
  size_t len = fb->len;
  esp_camera_fb_return(fb);

  if (code == 200) {
    framesSent++;
    applyCommands(http.getString());
    digitalWrite(STATUS_LED_PIN, HIGH);   // LED off = all good
  } else {
    framesFailed++;
    Serial.printf("Upload failed (%d bytes): %s\n", len,
                  code < 0 ? http.errorToString(code).c_str() : String(code).c_str());
    digitalWrite(STATUS_LED_PIN, LOW);    // red LED on = backend unreachable
  }
  http.end();
}

// =====================================================================
//  WiFi + OTA
// =====================================================================
void connectWiFi() {
  WiFi.mode(WIFI_STA);
  WiFi.setHostname(OTA_HOSTNAME);
  WiFi.setSleep(false);
  WiFi.begin(WIFI_SSID, WIFI_PASSWORD);
  Serial.printf("Connecting to %s", WIFI_SSID);
  unsigned long start = millis();
  while (WiFi.status() != WL_CONNECTED) {
    delay(500);
    Serial.print(".");
    if (millis() - start > 30000) {
      Serial.println("\nWiFi timeout, restarting...");
      ESP.restart();
    }
  }
  Serial.printf("\nWiFi connected, IP %s, RSSI %d dBm\n",
                WiFi.localIP().toString().c_str(), WiFi.RSSI());
}

void setupOTA() {
  ArduinoOTA.setHostname(OTA_HOSTNAME);
  ArduinoOTA.setPassword(OTA_PASSWORD);
  ArduinoOTA.onStart([]() {
    otaInProgress = true;
    digitalWrite(FLASH_LED_PIN, LOW);
    Serial.println("OTA update starting...");
  });
  ArduinoOTA.onEnd([]() { Serial.println("\nOTA done, rebooting"); });
  ArduinoOTA.onProgress([](unsigned int done, unsigned int total) {
    Serial.printf("OTA: %u%%\r", done * 100 / total);
  });
  ArduinoOTA.onError([](ota_error_t error) {
    Serial.printf("OTA error %u, restarting\n", error);
    delay(1000);
    ESP.restart();
  });
  ArduinoOTA.begin();
}

// =====================================================================
void setup() {
  WRITE_PERI_REG(RTC_CNTL_BROWN_OUT_REG, 0);
  Serial.begin(115200);
  Serial.println("\nFENIKS camera " FW_VERSION " (" CAMERA_ID ")");

  pinMode(FLASH_LED_PIN, OUTPUT);
  digitalWrite(FLASH_LED_PIN, LOW);
  pinMode(STATUS_LED_PIN, OUTPUT);
  digitalWrite(STATUS_LED_PIN, LOW);      // on until the first successful upload

  if (!initCamera()) {
    delay(5000);
    ESP.restart();
  }
  servoInit();
  connectWiFi();
  setupOTA();
  Serial.printf("Sending photos to http://%s:%d every %lu ms\n",
                BACKEND_HOST, BACKEND_PORT, uploadInterval);
}

void loop() {
  ArduinoOTA.handle();
  if (otaInProgress) return;

  if (WiFi.status() != WL_CONNECTED) {
    static unsigned long lastReconnect = 0;
    if (millis() - lastReconnect > 5000) {
      lastReconnect = millis();
      Serial.println("WiFi lost, reconnecting...");
      WiFi.reconnect();
    }
    delay(10);
    return;
  }

  if (millis() - lastUpload >= uploadInterval) {
    lastUpload = millis();
    uploadFrame();
  }
  delay(5);
}
