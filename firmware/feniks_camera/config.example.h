// =====================================================================
//  FENIKS camera - configuration
//
//  Copy this file to "config.h" (same folder) and fill in your values.
//  config.h is ignored by git, so your WiFi password never ends up
//  in the public repository.
// =====================================================================
#pragma once

// ---------- WiFi ----------
#define WIFI_SSID      "your-wifi-name"
#define WIFI_PASSWORD  "your-wifi-password"

// ---------- Backend (the PC running the FENIKS server) ----------
// IP address of the computer running the backend, e.g. "192.168.1.50".
// On Windows find it with:  ipconfig  ->  "IPv4 Address"
#define BACKEND_HOST   "192.168.1.50"
#define BACKEND_PORT   8000

// Unique name of this camera. Must match an entry in backend/cameras.json
// to get a proper name and map location (unknown IDs are added automatically).
#define CAMERA_ID      "cam1"

// How often a photo is sent (milliseconds). The backend can change this.
#define UPLOAD_INTERVAL_MS  1000

// ---------- Over-the-air updates ----------
// Requires Tools > Partition Scheme > "Minimal SPIFFS (1.9MB APP with OTA)".
#define OTA_HOSTNAME   "feniks-cam1"
#define OTA_PASSWORD   "camflash"
