/*
 * FENIKS - wildfire detection camera (AI-Thinker ESP32-CAM)
 *
 * The camera is the client. As fast as it can, over and over, it:
 *   1. takes a photo,
 *   2. sends it to the server with an HTTP POST to /upload,
 *   3. reads the server's reply and turns the servo / switches the flash.
 * The connection to the server stays open between photos (keep-alive),
 * so it doesn't have to connect again for every photo. The server answers
 * right away (its AI runs separately), so the camera never waits for the AI.
 *
 * Each photo carries the servo angle it was taken at (header X-Angle), or -1
 * if the servo was still turning. The server only follows the fire using
 * photos taken after the servo got where it was told to go.
 *
 * The reply from the server looks like this:
 *     angle=90
 *     flash=0
 *
 * Arduino IDE: Board = "AI Thinker ESP32-CAM"
 *              Partition Scheme = "Minimal SPIFFS (1.9MB APP with OTA)"
 *              (needed for OTA = uploading new code over WiFi)
 * Wiring:      servo signal -> IO13, servo + -> 5V, servo - -> GND
 */

#include "esp_camera.h"
#include <WiFi.h>
#include <HTTPClient.h>
#include <ArduinoOTA.h>
#include <Ticker.h>
#include "driver/ledc.h"
#include "soc/soc.h"
#include "soc/rtc_cntl_reg.h"

// ===================== Settings (change these) =====================
const char* WIFI_SSID     = "test";
const char* WIFI_PASSWORD = "testpass";
// Address of server.py. 192.168.137.1 is the laptop on a Windows hotspot.
const char* SERVER_URL    = "http://192.168.137.1:8000/upload";
const int   INTERVAL_MS   = 0;      // pause between photos, 0 = as fast as possible

// OTA: after one USB upload, pick "fire-detection" under Tools > Port
const char* OTA_NAME      = "fire-detection";
const char* OTA_PASSWORD  = "camflash";

const int SERVO_PIN = 13;
const int FLASH_PIN = 4;            // the bright white LED on the board
const bool SERVO_INVERT = true;     // flips left/right to match our mounting
// Servo speed in degrees per second. An SG90 at full speed does about 600 deg/s,
// so 300 = 50%. Slower = smaller current spikes when it moves. 0 = full speed.
const float SERVO_SPEED = 300;
const int SERVO_SETTLE_MS = 200;    // wait after arriving (servo stops shaking, fresh photo)

// ===================== Camera =====================
void setupCamera() {
  camera_config_t config = {};
  // AI-Thinker ESP32-CAM pin numbers
  config.pin_d0 = 5;    config.pin_d1 = 18;   config.pin_d2 = 19;   config.pin_d3 = 21;
  config.pin_d4 = 36;   config.pin_d5 = 39;   config.pin_d6 = 34;   config.pin_d7 = 35;
  config.pin_xclk = 0;  config.pin_pclk = 22; config.pin_vsync = 25; config.pin_href = 23;
  config.pin_sccb_sda = 26;  config.pin_sccb_scl = 27;
  config.pin_pwdn = 32;      config.pin_reset = -1;

  config.ledc_channel = LEDC_CHANNEL_0;   // the camera clock uses timer 0 / channel 0
  config.ledc_timer   = LEDC_TIMER_0;
  config.xclk_freq_hz = 20000000;
  config.pixel_format = PIXFORMAT_JPEG;
  config.frame_size   = FRAMESIZE_VGA;    // 640x480
  config.jpeg_quality = 12;               // 0-63, lower = better quality
  config.fb_count     = 2;
  config.fb_location  = CAMERA_FB_IN_PSRAM;
  config.grab_mode    = CAMERA_GRAB_LATEST;  // always send the newest photo

  if (esp_camera_init(&config) != ESP_OK) {
    Serial.println("Camera failed to start, restarting...");
    delay(3000);
    ESP.restart();
  }

  // The OV3660 sensor is mounted upside down and a bit dark by default
  sensor_t* s = esp_camera_sensor_get();
  if (s->id.PID == OV3660_PID) {
    s->set_vflip(s, 1);
    s->set_brightness(s, 1);
    s->set_saturation(s, -2);
  }
}

// ===================== Servo =====================
// A servo is controlled by a pulse every 20 ms (50 Hz):
// 0.5 ms pulse = 0 degrees, 2.5 ms pulse = 180 degrees.
// We use timer 2 / channel 4 so we don't disturb the camera's timer 0.
void setupServo() {
  ledc_timer_config_t timer = {};
  timer.speed_mode      = LEDC_LOW_SPEED_MODE;
  timer.timer_num       = LEDC_TIMER_2;
  timer.duty_resolution = LEDC_TIMER_14_BIT;   // duty goes from 0 to 16383
  timer.freq_hz         = 50;
  timer.clk_cfg         = LEDC_AUTO_CLK;
  ledc_timer_config(&timer);

  ledc_channel_config_t channel = {};
  channel.gpio_num   = SERVO_PIN;
  channel.speed_mode = LEDC_LOW_SPEED_MODE;
  channel.channel    = LEDC_CHANNEL_4;
  channel.timer_sel  = LEDC_TIMER_2;
  channel.duty       = 0;
  ledc_channel_config(&channel);
}

volatile int servoAngle = 90;           // where the servo should go (from the server)
volatile float servoPosition = 90;      // where it is right now, moves step by step
volatile unsigned long servoArrivedAt = 0;  // when it last reached servoAngle
Ticker servoTicker;                     // calls stepServo() every 20 ms in the background

void setServoAngle(float angle) {
  if (SERVO_INVERT) angle = 180 - angle;
  float pulse_us = 500 + angle / 180 * 2000;         // angle -> pulse length (0.5-2.5 ms)
  int duty = pulse_us * 16383 / 20000;               // pulse length -> duty
  ledc_set_duty(LEDC_LOW_SPEED_MODE, LEDC_CHANNEL_4, duty);
  ledc_update_duty(LEDC_LOW_SPEED_MODE, LEDC_CHANNEL_4);
}

// Every 20 ms (once per servo pulse), move a small step towards servoAngle.
// This runs on its own, so the servo moves smoothly even while a photo is uploading.
void stepServo() {
  float target = servoAngle;
  if (servoPosition == target) return;
  float step = SERVO_SPEED * 0.02;                   // degrees per 20 ms
  if (SERVO_SPEED <= 0 || fabs(target - servoPosition) <= step) {
    servoPosition = target;                          // arrived
    servoArrivedAt = millis();
  } else {
    servoPosition += (target > servoPosition) ? step : -step;
  }
  setServoAngle(servoPosition);
}

// Was the servo standing still at its target long enough for a sharp, fresh photo?
bool servoSettled() {
  return servoPosition == servoAngle && millis() - servoArrivedAt > SERVO_SETTLE_MS;
}

// ===================== Server reply =====================
// Finds "key=" in the reply and returns the number after it (-1 if missing).
int readValue(String reply, String key) {
  int start = reply.indexOf(key + "=");
  if (start < 0) return -1;
  return reply.substring(start + key.length() + 1).toInt();
}

// ===================== Send one photo =====================
HTTPClient http;     // kept between photos so the connection can stay open
WiFiClient wifi;     // the network connection HTTPClient uses

void sendPhoto() {
  // Was the servo standing still when this photo was taken?
  bool settled = servoSettled();
  unsigned long start = millis();
  camera_fb_t* photo = esp_camera_fb_get();
  if (!photo) {
    Serial.printf("Could not take a photo (waited %lu ms)\n", millis() - start);
    return;
  }
  unsigned long captured = millis();
  http.setReuse(true);                 // keep the connection open for the next photo
  http.begin(wifi, SERVER_URL);
  http.setTimeout(5000);               // give up after 5 s if the server doesn't answer
  http.addHeader("Content-Type", "image/jpeg");
  http.addHeader("X-Angle", String(settled ? servoAngle : -1));
  int code = http.POST(photo->buf, photo->len);
  // Send every piece of the photo immediately ("no delay"). By default the ESP32
  // holds back the last small piece of each photo until the laptop confirms the
  // previous ones, and Windows waits up to 200 ms before confirming. That made
  // some photos arrive 200 ms late. (Takes effect from the next photo on.)
  wifi.setNoDelay(true);
  int size = photo->len;
  esp_camera_fb_return(photo);         // free the photo memory

  if (code == 200) {
    String reply = http.getString();
    int angle = readValue(reply, "angle");
    int flash = readValue(reply, "flash");
    if (angle >= 0) servoAngle = constrain(angle, 45, 135);   // stepServo() moves it there
    if (flash >= 0) digitalWrite(FLASH_PIN, flash == 1 ? HIGH : LOW);
  }
  // One line per photo, to find where the time goes when the video freezes:
  // "camera" = waiting for the photo, "upload" = sending it and getting the reply.
  unsigned long total = millis() - start;
  Serial.printf("%s%d KB  camera %lu ms  upload %lu ms  WiFi %d dBm",
                total > 500 ? "SLOW  " : "", size / 1024, captured - start,
                millis() - captured, WiFi.RSSI());
  if (code == 200) Serial.println();
  else Serial.printf("  FAILED: %s\n", http.errorToString(code).c_str());
  http.end();
}

// ===================== Main program =====================
void setup() {
  WRITE_PERI_REG(RTC_CNTL_BROWN_OUT_REG, 0);   // ignore short voltage dips
  Serial.begin(115200);

  pinMode(FLASH_PIN, OUTPUT);
  digitalWrite(FLASH_PIN, LOW);

  setupCamera();
  setupServo();
  setServoAngle(90);
  servoTicker.attach_ms(20, stepServo);

  WiFi.begin(WIFI_SSID, WIFI_PASSWORD);
  WiFi.setSleep(false);
  Serial.print("Connecting to WiFi");
  while (WiFi.status() != WL_CONNECTED) {
    delay(500);
    Serial.print(".");
  }
  Serial.print("\nConnected, IP address: ");
  Serial.println(WiFi.localIP());

  // Allow uploading new code over WiFi
  ArduinoOTA.setHostname(OTA_NAME);
  ArduinoOTA.setPassword(OTA_PASSWORD);
  ArduinoOTA.begin();
}

void loop() {
  unsigned long start = millis();

  if (WiFi.status() == WL_CONNECTED) {
    sendPhoto();
  } else {
    WiFi.reconnect();
    delay(1000);
  }

  // Check for OTA uploads, then wait if INTERVAL_MS is set
  do {
    ArduinoOTA.handle();
  } while (millis() - start < INTERVAL_MS);
}
