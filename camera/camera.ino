/*
 * FENIKS - wildfire detection camera (AI-Thinker ESP32-CAM)
 *
 * The camera is a small web server. The Python server (server.py) calls
 * these three addresses every second:
 *
 *   GET /capture          -> returns a photo (JPEG)
 *   GET /servo?angle=90   -> turns the camera (45..135 degrees)
 *   GET /flash?on=1       -> flash LED on (on=0 turns it off)
 *
 * Arduino IDE: Board = "AI Thinker ESP32-CAM"
 *              Partition Scheme = "Minimal SPIFFS (1.9MB APP with OTA)"
 *              (needed for OTA = uploading new code over WiFi)
 * Wiring:      servo signal -> IO13, servo + -> 5V, servo - -> GND
 */

#include "esp_camera.h"
#include <WiFi.h>
#include <WebServer.h>
#include <ArduinoOTA.h>
#include "driver/ledc.h"
#include "soc/soc.h"
#include "soc/rtc_cntl_reg.h"

// ===================== Settings (change these) =====================
const char* WIFI_SSID     = "your-wifi-name";
const char* WIFI_PASSWORD = "your-wifi-password";

// OTA: after one USB upload, pick "fire-detection" under Tools > Port
const char* OTA_NAME      = "fire-detection";
const char* OTA_PASSWORD  = "camflash";

const int SERVO_PIN = 13;
const int FLASH_PIN = 4;            // the bright white LED on the board
const bool SERVO_INVERT = true;     // flips left/right to match our mounting

WebServer server(80);               // web server on the normal HTTP port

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
  config.grab_mode    = CAMERA_GRAB_LATEST;  // always give the newest photo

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

void setServoAngle(int angle) {
  if (SERVO_INVERT) angle = 180 - angle;
  int pulse_us = map(angle, 0, 180, 500, 2500);      // angle -> pulse length
  int duty = (long)pulse_us * 16383 / 20000;         // pulse length -> duty
  ledc_set_duty(LEDC_LOW_SPEED_MODE, LEDC_CHANNEL_4, duty);
  ledc_update_duty(LEDC_LOW_SPEED_MODE, LEDC_CHANNEL_4);
}

// ===================== Web server addresses =====================
// GET /capture -> take a photo and send it back as a JPEG
void handleCapture() {
  camera_fb_t* photo = esp_camera_fb_get();
  if (!photo) {
    server.send(500, "text/plain", "Could not take a photo");
    return;
  }
  server.setContentLength(photo->len);
  server.send(200, "image/jpeg", "");
  server.sendContent((const char*)photo->buf, photo->len);
  esp_camera_fb_return(photo);         // free the photo memory
}

// GET /servo?angle=90 -> turn the camera
void handleServo() {
  int angle = constrain(server.arg("angle").toInt(), 45, 135);
  setServoAngle(angle);
  server.send(200, "text/plain", String(angle));
}

// GET /flash?on=1 -> flash on, /flash?on=0 -> flash off
void handleFlash() {
  bool on = server.arg("on") == "1";
  digitalWrite(FLASH_PIN, on ? HIGH : LOW);
  server.send(200, "text/plain", on ? "ON" : "OFF");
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

  WiFi.begin(WIFI_SSID, WIFI_PASSWORD);
  WiFi.setSleep(false);
  Serial.print("Connecting to WiFi");
  while (WiFi.status() != WL_CONNECTED) {
    delay(500);
    Serial.print(".");
  }
  Serial.print("\nConnected. Put this IP into server.py: ");
  Serial.println(WiFi.localIP());

  // The three addresses the Python server uses
  server.on("/capture", handleCapture);
  server.on("/servo", handleServo);
  server.on("/flash", handleFlash);
  server.begin();

  // Allow uploading new code over WiFi
  ArduinoOTA.setHostname(OTA_NAME);
  ArduinoOTA.setPassword(OTA_PASSWORD);
  ArduinoOTA.begin();
}

void loop() {
  server.handleClient();   // answer requests from server.py
  ArduinoOTA.handle();     // check for new code over WiFi
}
