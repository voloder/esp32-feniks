/* FENIKS dashboard */
"use strict";

const state = {
  cameras: {},        // id -> camera
  alerts: new Map(),  // id -> alert
  model: null,
  selected: null,
  frames: {},         // camera id -> last frame info
  soundOn: false,
  connected: false,
  newAlertIds: new Set(),
};

const $ = (id) => document.getElementById(id);
const canvas = $("canvas");
const ctx = canvas.getContext("2d");
const KIND_LABEL = { fire: "Fire", smoke: "Smoke", "fire+smoke": "Fire and smoke" };
const POINTS = ["N", "NE", "E", "SE", "S", "SW", "W", "NW"];

// ------------------------------------------------------------------ helpers
function compass(deg) {
  if (deg === null || deg === undefined) return "";
  return `${Math.round(deg)}° ${POINTS[Math.round(deg / 45) % 8]}`;
}
function clockTime(t) {
  return new Date(t * 1000).toLocaleTimeString([], { hour: "2-digit", minute: "2-digit", second: "2-digit" });
}
function ago(t) {
  if (!t) return "never";
  const s = Math.max(0, Math.round(Date.now() / 1000 - t));
  if (s < 3) return "just now";
  if (s < 60) return `${s} s ago`;
  if (s < 3600) return `${Math.round(s / 60)} min ago`;
  return `${Math.round(s / 3600)} h ago`;
}
function duration(a, b) {
  const s = Math.max(0, Math.round(b - a));
  if (s < 60) return `${s} s`;
  if (s < 3600) return `${Math.round(s / 60)} min`;
  return `${(s / 3600).toFixed(1)} h`;
}
function camName(id) {
  const c = state.cameras[id];
  return c ? c.name : id;
}
function signalWord(rssi) {
  if (rssi === null || rssi === undefined) return "";
  if (rssi > -60) return "good";
  if (rssi > -72) return "fair";
  return "weak";
}
async function post(url, body) {
  const res = await fetch(url, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(body || {}),
  });
  if (!res.ok) throw new Error(`${res.status} ${await res.text()}`);
  return res.json();
}
function openAlerts() {
  return [...state.alerts.values()].filter((a) => !a.resolution).sort((a, b) => {
    if (a.status !== b.status) return a.status === "active" ? -1 : 1;
    return b.started_at - a.started_at;
  });
}

// --------------------------------------------------------------- websocket
function connect() {
  const ws = new WebSocket(`${location.protocol === "https:" ? "wss" : "ws"}://${location.host}/ws`);
  let ping;
  ws.onopen = () => {
    state.connected = true;
    ping = setInterval(() => ws.readyState === 1 && ws.send("ping"), 20000);
  };
  ws.onclose = () => {
    state.connected = false;
    clearInterval(ping);
    renderStatus();
    setTimeout(connect, 2000);
  };
  ws.onmessage = (ev) => handle(JSON.parse(ev.data));
}

function handle(msg) {
  if (msg.type === "state") {
    state.cameras = Object.fromEntries(msg.cameras.map((c) => [c.id, c]));
    state.alerts = new Map(msg.alerts.map((a) => [a.id, a]));
    state.model = msg.model;
    for (const c of msg.cameras) if (c.last_result) state.frames[c.id] = c.last_result;
    if (!state.selected || !state.cameras[state.selected]) state.selected = msg.cameras[0]?.id || null;
    renderAll();
    if (state.selected && state.frames[state.selected]) loadFrame(state.selected);
  } else if (msg.type === "cameras") {
    for (const c of msg.cameras) state.cameras[c.id] = c;
    state.model = msg.model;
    if (!state.selected && msg.cameras.length) state.selected = msg.cameras[0].id;
    renderTabs(); renderControls(); renderTelemetry(); renderStatus(); renderMap(); renderCaption();
  } else if (msg.type === "frame") {
    state.cameras[msg.camera.id] = msg.camera;
    state.frames[msg.camera.id] = msg.frame;
    if (!state.selected) { state.selected = msg.camera.id; renderTabs(); }
    if (msg.camera.id === state.selected) { loadFrame(msg.camera.id); renderTelemetry(); }
  } else if (msg.type === "alert") {
    state.alerts.set(msg.alert.id, msg.alert);
    if (msg.event === "new" || msg.event === "reactivated") onNewAlert(msg.alert);
    renderAlerts(); renderStatus(); renderMap(); renderTabs();
  }
}

// ------------------------------------------------------------------ frames
let drawToken = 0;
function loadFrame(camId) {
  const frame = state.frames[camId];
  if (!frame) return;
  const token = ++drawToken;
  const img = new Image();
  img.onload = () => {
    if (token !== drawToken) return;   // a newer frame is already loading
    drawFrame(img, frame);
  };
  img.src = `/api/cameras/${encodeURIComponent(camId)}/image.jpg?seq=${frame.seq}`;
}

function drawFrame(img, frame) {
  canvas.width = img.naturalWidth;
  canvas.height = img.naturalHeight;
  ctx.drawImage(img, 0, 0);
  const w = canvas.width, h = canvas.height;
  const line = Math.max(2, Math.round(w / 260));
  ctx.font = `600 ${Math.max(13, Math.round(w / 38))}px "Barlow Condensed", sans-serif`;
  for (const d of frame.detections) {
    const [x1, y1, x2, y2] = [d.box[0] * w, d.box[1] * h, d.box[2] * w, d.box[3] * h];
    const color = d.kind === "fire" ? "#e0452b" : "#e9a23b";
    ctx.strokeStyle = color;
    ctx.lineWidth = line;
    ctx.strokeRect(x1, y1, x2 - x1, y2 - y1);
    const label = `${d.kind === "fire" ? "Fire" : "Smoke"} ${Math.round(d.confidence * 100)}%`;
    const tw = ctx.measureText(label).width + 10;
    const th = parseInt(ctx.font.match(/(\d+)px/)[1], 10) + 6;
    const ly = y1 - th < 0 ? y1 : y1 - th;
    ctx.fillStyle = color;
    ctx.fillRect(x1 - line / 2, ly, tw, th);
    ctx.fillStyle = "#17231e";
    ctx.fillText(label, x1 + 5, ly + th - 6);
  }
  $("frame-empty").hidden = true;
  renderCaption();
}

function renderCaption() {
  const cam = state.cameras[state.selected];
  const frame = state.frames[state.selected];
  const el = $("frame-caption");
  $("frame").classList.toggle("is-offline", !!cam && !cam.online);
  const empty = $("frame-empty");
  if (!frame) {
    empty.hidden = false;
    empty.firstElementChild.textContent = cam && !cam.online && cam.last_seen === null
      ? `${cam.name} has not sent a photo since the server started.`
      : "Waiting for the first photo from the camera.";
    ctx.clearRect(0, 0, canvas.width, canvas.height);
  }
  if (!cam || !frame) { el.textContent = ""; return; }
  const light = frame.lighting;
  const lightText = !light ? "Model loading, not analysed yet"
    : light.mode === "day" ? "Daylight"
    : light.mode === "dusk" ? "Low light, shown brightened"
    : light.mode === "night" ? "Night, shown brightened, glow check on"
    : "Hazy or overexposed, contrast enhanced for analysis";
  const left = cam.online ? `${cam.name}, photo at ${clockTime(frame.time)}`
                          : `${cam.name} is offline. Last photo ${ago(cam.last_seen)}`;
  el.innerHTML = "";
  const a = document.createElement("span"); a.textContent = left;
  const b = document.createElement("span"); b.textContent = lightText;
  el.append(a, b);
}

// ------------------------------------------------------------------ render
function renderAll() {
  renderTabs(); renderControls(); renderTelemetry(); renderAlerts(); renderStatus(); renderMap(); renderCaption();
}

function renderTabs() {
  const nav = $("camera-tabs");
  const cams = Object.values(state.cameras);
  nav.innerHTML = "";
  const alarmCams = new Set(openAlerts().filter((a) => a.status === "active").map((a) => a.camera_id));
  for (const c of cams) {
    const b = document.createElement("button");
    b.className = "tab";
    b.setAttribute("role", "tab");
    b.setAttribute("aria-selected", c.id === state.selected);
    const dot = document.createElement("span");
    dot.className = "dot" + (alarmCams.has(c.id) ? " alarm" : c.online ? " on" : "");
    b.append(dot, document.createTextNode(c.name));
    b.onclick = () => { state.selected = c.id; drawToken++; renderAll(); loadFrame(c.id); };
    nav.append(b);
  }
}

let sliderBusy = false;
function renderControls() {
  const cam = state.cameras[state.selected];
  const controls = document.querySelectorAll(".controls button, .controls input, .controls select");
  controls.forEach((el) => (el.disabled = !cam));
  if (!cam) return;
  const slider = $("pan-slider");
  slider.min = cam.pan_min; slider.max = cam.pan_max;
  if (!sliderBusy) slider.value = cam.pan_target;
  $("patrol").setAttribute("aria-pressed", cam.patrol);
  $("flash").setAttribute("aria-pressed", cam.flash);
  const sel = $("framesize");
  if (sel.options.length !== Object.keys(cam.framesizes).length) {
    sel.innerHTML = "";
    for (const [v, label] of Object.entries(cam.framesizes)) sel.add(new Option(label, v));
  }
  sel.value = String(cam.framesize);
}

function renderTelemetry() {
  const cam = state.cameras[state.selected];
  const frame = state.frames[state.selected];
  const dl = $("telemetry");
  dl.innerHTML = "";
  if (!cam) return;
  const model = state.model;
  const rows = [
    ["Status", cam.online ? "Online" : "Offline"],
    ["Wi-Fi signal", cam.rssi != null ? `${cam.rssi} dBm, ${signalWord(cam.rssi)}` : "–"],
    ["Photos per second", cam.fps ? cam.fps.toFixed(1) : "–"],
    ["Photo size", cam.upload_kb ? `${Math.round(cam.upload_kb)} KB` : "–"],
    ["Analysis time", frame?.inference_ms != null ? `${frame.inference_ms} ms` : "–"],
    ["Looking towards", compass(cam.bearing)],
    ["Camera angle", cam.pan != null ? `${cam.pan}°` : "–"],
    ["Uptime", cam.uptime != null ? duration(0, cam.uptime) : "–"],
    ["Detection model", !model ? "–" : model.error ? "Failed to load" : model.ready ? "Ready" : "Loading…"],
  ];
  for (const [k, v] of rows) {
    const div = document.createElement("div");
    const dt = document.createElement("dt"); dt.textContent = k;
    const dd = document.createElement("dd"); dd.textContent = v;
    div.append(dt, dd); dl.append(div);
  }
}

function renderAlerts() {
  const list = $("alerts");
  const tpl = $("alert-template");
  const open = openAlerts();
  list.innerHTML = "";
  $("alerts-empty").hidden = open.length > 0;
  const now = Date.now() / 1000;

  for (const a of open) {
    const li = tpl.content.firstElementChild.cloneNode(true);
    if (a.kind.includes("fire")) li.classList.add("alert--fire");
    if (state.newAlertIds.has(a.id) && !a.acknowledged_at) li.classList.add("alert--new");
    const img = li.querySelector(".alert__photo");
    img.src = `/api/alerts/${a.id}/snapshot.jpg?v=${Math.round(a.max_confidence * 1000)}`;
    img.alt = `Photo of the ${KIND_LABEL[a.kind].toLowerCase()} detection`;
    img.onclick = () => lightbox(img.src);
    li.querySelector(".alert__kind").textContent = KIND_LABEL[a.kind];
    const where = [camName(a.camera_id)];
    if (a.bearing != null) where.push(`bearing ${compass(a.bearing)}`);
    where.push(`${Math.round(a.max_confidence * 100)}% confidence`);
    li.querySelector(".alert__meta").textContent = where.join(", ");
    const stateText = a.status === "active"
      ? `Detected since ${clockTime(a.started_at)} (${duration(a.started_at, now)}), seen in ${a.frames} photos`
      : `Not seen for ${duration(a.last_seen, now)}. Started ${clockTime(a.started_at)}`;
    li.querySelector(".alert__state").textContent =
      stateText + (a.acknowledged_at ? ". Acknowledged" : "") + (a.lighting && a.lighting !== "day" ? `. Light: ${a.lighting}` : "");
    const ack = li.querySelector('[data-action="acknowledge"]');
    ack.hidden = !!a.acknowledged_at;
    li.querySelectorAll("[data-action]").forEach((btn) => (btn.onclick = () => alertAction(a, btn.dataset.action)));
    list.append(li);
  }

  const hist = $("history");
  hist.innerHTML = "";
  const closed = [...state.alerts.values()].filter((a) => a.resolution).sort((a, b) => b.resolved_at - a.resolved_at).slice(0, 15);
  $("history-empty").hidden = closed.length > 0;
  for (const a of closed) {
    const li = document.createElement("li");
    const k = document.createElement("span"); k.className = "h-kind"; k.textContent = KIND_LABEL[a.kind];
    const r = document.createElement("span");
    r.className = "h-res " + a.resolution;
    r.textContent = a.resolution === "confirmed" ? "Confirmed fire" : "False alarm";
    const m = document.createElement("span"); m.className = "h-meta";
    m.textContent = `${camName(a.camera_id)}, ${new Date(a.started_at * 1000).toLocaleString()}, lasted ${duration(a.started_at, a.ended_at || a.resolved_at)}`;
    li.append(k, r, m);
    li.onclick = () => lightbox(`/api/alerts/${a.id}/snapshot.jpg`);
    li.style.cursor = "zoom-in";
    hist.append(li);
  }
}

function renderStatus() {
  const bar = $("status");
  const title = $("status-title");
  const detail = $("status-detail");
  const open = openAlerts();
  const active = open.filter((a) => a.status === "active");
  const unacked = active.filter((a) => !a.acknowledged_at);
  const cams = Object.values(state.cameras);
  const online = cams.filter((c) => c.online);

  bar.className = "status";
  $("ack-all").hidden = unacked.length === 0;

  if (!state.connected) {
    bar.classList.add("status--offline");
    title.textContent = "No connection to the server";
    detail.textContent = "Reconnecting. Check that the FENIKS backend is running.";
  } else if (active.length) {
    const top = active.find((a) => a.kind.includes("fire")) || active[0];
    const hasFire = active.some((a) => a.kind.includes("fire"));
    // Unacknowledged alerts always flash red; once acknowledged, smoke turns amber.
    bar.classList.add(hasFire || unacked.length ? "status--alarm" : "status--smoke");
    if (unacked.length) bar.classList.add("status--unacked");
    title.textContent = `${KIND_LABEL[top.kind]} detected` + (top.bearing != null ? `, bearing ${compass(top.bearing)}` : "");
    const more = active.length > 1 ? `. ${active.length} active alerts` : "";
    detail.textContent = `${camName(top.camera_id)}, since ${clockTime(top.started_at)}, ${Math.round(top.max_confidence * 100)}% confidence${more}`;
  } else if (open.length) {
    bar.classList.add("status--smoke");
    title.textContent = "Waiting for a decision";
    detail.textContent = `${open.length} alert${open.length > 1 ? "s" : ""} no longer detected. Mark each as a confirmed fire or a false alarm.`;
  } else if (cams.length && !online.length) {
    bar.classList.add("status--offline");
    title.textContent = "No camera online";
    detail.textContent = `Last photo ${ago(Math.max(...cams.map((c) => c.last_seen || 0)))}.`;
  } else if (!cams.length) {
    bar.classList.add("status--offline");
    title.textContent = "Waiting for cameras";
    detail.textContent = "No camera has sent a photo yet.";
  } else {
    bar.classList.add("status--clear");
    title.textContent = "All clear";
    const model = state.model && !state.model.ready ? " Detection model is loading." : "";
    detail.textContent = `${online.length} of ${cams.length} camera${cams.length > 1 ? "s" : ""} watching.${model}`;
  }
  updateTitleBlink(unacked.length > 0);
}

// --------------------------------------------------------------------- map
let map = null;
const mapLayers = { cams: null };
function renderMap() {
  const el = $("map");
  if (!window.L) {
    el.innerHTML = '<div class="map-fallback">Map needs an internet connection.</div>';
    return;
  }
  const cams = Object.values(state.cameras).filter((c) => c.lat != null && c.lon != null);
  if (!map) {
    if (!cams.length) return;
    map = L.map(el, { zoomControl: true, attributionControl: true }).setView([cams[0].lat, cams[0].lon], 12);
    L.tileLayer("https://{s}.tile.openstreetmap.org/{z}/{x}/{y}.png", {
      maxZoom: 18,
      attribution: "&copy; OpenStreetMap contributors",
    }).addTo(map);
    mapLayers.cams = L.layerGroup().addTo(map);
  }
  mapLayers.cams.clearLayers();
  const alarmCams = new Set(openAlerts().filter((a) => a.status === "active").map((a) => a.camera_id));
  for (const c of cams) {
    const look = c.bearing ?? c.heading;
    const half = (c.fov || 66) / 2;
    const pts = [[c.lat, c.lon]];
    for (let b = look - half; b <= look + half; b += 4) pts.push(destination(c.lat, c.lon, b, 3));
    pts.push(destination(c.lat, c.lon, look + half, 3));
    L.polygon(pts, {
      color: alarmCams.has(c.id) ? "#e0452b" : "#1f6b52",
      weight: 2, fillOpacity: 0.25,
    }).addTo(mapLayers.cams);
    L.circleMarker([c.lat, c.lon], {
      radius: 7, weight: 2, color: "#fff",
      fillColor: alarmCams.has(c.id) ? "#e0452b" : c.online ? "#74b49b" : "#8f9c8b", fillOpacity: 1,
    }).bindTooltip(`${c.name}${c.location ? ", " + c.location : ""}`).addTo(mapLayers.cams);
  }
  for (const a of openAlerts()) {
    const c = state.cameras[a.camera_id];
    if (!c || c.lat == null || a.bearing == null) continue;
    L.polyline([[c.lat, c.lon], destination(c.lat, c.lon, a.bearing, 8)], {
      color: a.kind.includes("fire") ? "#e0452b" : "#e9a23b",
      weight: 3, dashArray: a.status === "active" ? null : "6 6",
    }).bindTooltip(`${KIND_LABEL[a.kind]}, bearing ${compass(a.bearing)}`).addTo(mapLayers.cams);
  }
}

function destination(lat, lon, bearingDeg, km) {
  const R = 6371, d = km / R, b = (bearingDeg * Math.PI) / 180;
  const p1 = (lat * Math.PI) / 180, l1 = (lon * Math.PI) / 180;
  const p2 = Math.asin(Math.sin(p1) * Math.cos(d) + Math.cos(p1) * Math.sin(d) * Math.cos(b));
  const l2 = l1 + Math.atan2(Math.sin(b) * Math.sin(d) * Math.cos(p1), Math.cos(d) - Math.sin(p1) * Math.sin(p2));
  return [(p2 * 180) / Math.PI, (l2 * 180) / Math.PI];
}

// ----------------------------------------------------------------- actions
async function alertAction(alert, action) {
  try {
    if (action === "show") {
      state.selected = alert.camera_id;
      renderAll();
      loadFrame(alert.camera_id);
      if (alert.pan != null) await post(`/api/cameras/${encodeURIComponent(alert.camera_id)}/command`, { pan: alert.pan });
      $("frame").scrollIntoView({ behavior: "smooth", block: "center" });
    } else if (action === "acknowledge") {
      state.alerts.set(alert.id, await post(`/api/alerts/${alert.id}/acknowledge`));
    } else {
      state.alerts.set(alert.id, await post(`/api/alerts/${alert.id}/resolve`, { resolution: action }));
    }
    renderAlerts(); renderStatus(); renderMap();
  } catch (e) {
    console.error(e);
  }
}

$("ack-all").onclick = async () => {
  for (const a of openAlerts().filter((x) => x.status === "active" && !x.acknowledged_at)) {
    await alertAction(a, "acknowledge");
  }
};

function command(body) {
  const id = state.selected;
  if (!id) return;
  post(`/api/cameras/${encodeURIComponent(id)}/command`, body)
    .then((cam) => { state.cameras[id] = cam; renderControls(); renderTelemetry(); renderMap(); })
    .catch(console.error);
}

function holdButton(el, step) {
  let timer = null;
  const start = (e) => { e.preventDefault(); command({ pan_step: step }); timer = setInterval(() => command({ pan_step: step }), 300); };
  const stop = () => { clearInterval(timer); timer = null; };
  el.addEventListener("pointerdown", start);
  ["pointerup", "pointerleave", "pointercancel"].forEach((ev) => el.addEventListener(ev, stop));
  el.addEventListener("keydown", (e) => { if (e.key === "Enter" || e.key === " ") { e.preventDefault(); command({ pan_step: step }); } });
}
holdButton($("pan-left"), -5);
holdButton($("pan-right"), 5);
$("pan-center").onclick = () => command({ pan: 90 });
const slider = $("pan-slider");
slider.addEventListener("input", () => (sliderBusy = true));
slider.addEventListener("change", () => { sliderBusy = false; command({ pan: Number(slider.value) }); });
$("patrol").onclick = () => command({ patrol: $("patrol").getAttribute("aria-pressed") !== "true" });
$("flash").onclick = () => command({ flash: $("flash").getAttribute("aria-pressed") !== "true" });
$("framesize").onchange = (e) => command({ framesize: Number(e.target.value) });

function lightbox(src) {
  const box = document.createElement("div");
  box.className = "lightbox";
  const img = document.createElement("img");
  img.src = src; img.alt = "Alert photo";
  box.append(img);
  box.onclick = () => box.remove();
  document.addEventListener("keydown", function esc(e) { if (e.key === "Escape") { box.remove(); document.removeEventListener("keydown", esc); } });
  document.body.append(box);
}

// ------------------------------------------------------- sound + notices
let audio = null;
$("sound-toggle").onclick = async () => {
  state.soundOn = !state.soundOn;
  const btn = $("sound-toggle");
  btn.setAttribute("aria-pressed", state.soundOn);
  btn.textContent = state.soundOn ? "Alarm sound on" : "Turn on alarm sound";
  if (state.soundOn) {
    audio = audio || new (window.AudioContext || window.webkitAudioContext)();
    await audio.resume();
    beep(880, 0.12);   // confirms the sound works
    if ("Notification" in window && Notification.permission === "default") Notification.requestPermission();
  }
};

function beep(freq, len, when = 0) {
  if (!audio) return;
  const t = audio.currentTime + when;
  const osc = audio.createOscillator();
  const gain = audio.createGain();
  osc.type = "square";
  osc.frequency.setValueAtTime(freq, t);
  gain.gain.setValueAtTime(0.0001, t);
  gain.gain.exponentialRampToValueAtTime(0.18, t + 0.02);
  gain.gain.exponentialRampToValueAtTime(0.0001, t + len);
  osc.connect(gain).connect(audio.destination);
  osc.start(t); osc.stop(t + len + 0.02);
}

// Two-tone siren every 2 seconds while an active alert is unacknowledged.
setInterval(() => {
  const ringing = openAlerts().some((a) => a.status === "active" && !a.acknowledged_at);
  if (state.soundOn && ringing) {
    beep(960, 0.32, 0); beep(760, 0.32, 0.36); beep(960, 0.32, 0.72); beep(760, 0.32, 1.08);
  }
}, 2000);

function onNewAlert(alert) {
  state.newAlertIds.add(alert.id);
  // Jump to the camera that sees the fire, unless the current one has its own alarm.
  const currentBusy = openAlerts().some((a) => a.camera_id === state.selected && a.status === "active" && a.id !== alert.id);
  if (alert.camera_id !== state.selected && !currentBusy) {
    state.selected = alert.camera_id;
    renderAll();
    loadFrame(alert.camera_id);
  }
  const title = `${KIND_LABEL[alert.kind]} detected`;
  const body = `${camName(alert.camera_id)}${alert.bearing != null ? ", bearing " + compass(alert.bearing) : ""}, ${Math.round(alert.max_confidence * 100)}% confidence`;
  if ("Notification" in window && Notification.permission === "granted") {
    const n = new Notification(`FENIKS: ${title}`, { body, tag: `feniks-${alert.id}`, requireInteraction: true });
    n.onclick = () => { window.focus(); n.close(); };
  }
}

const baseTitle = document.title;
let blink = null;
function updateTitleBlink(on) {
  if (on && !blink) {
    let flip = false;
    blink = setInterval(() => { document.title = (flip = !flip) ? "ALARM: fire or smoke" : baseTitle; }, 900);
  } else if (!on && blink) {
    clearInterval(blink); blink = null; document.title = baseTitle;
  }
}

// ------------------------------------------------------------------- clock
setInterval(() => {
  $("clock").textContent = new Date().toLocaleTimeString([], { hour: "2-digit", minute: "2-digit", second: "2-digit" });
}, 1000);
// Refresh "x s ago" style texts.
setInterval(() => { renderAlerts(); renderStatus(); renderCaption(); }, 5000);

connect();
