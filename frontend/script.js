const API_URL = "http://localhost:8000"; // change if backend runs elsewhere
const CAPTURE_INTERVAL_MS = 1200;         // how often a frame is sent to the API
const DROWSY_STREAK_THRESHOLD = 3;        // consecutive drowsy frames before alarm

const video = document.getElementById("video");
const canvas = document.getElementById("canvas");
const startBtn = document.getElementById("startBtn");
const stopBtn = document.getElementById("stopBtn");
const statusBox = document.getElementById("statusBox");
const eyeResult = document.getElementById("eyeResult");
const mouthResult = document.getElementById("mouthResult");
const eventCountEl = document.getElementById("eventCount");
const eventLogEl = document.getElementById("eventLog");
const apiStatusEl = document.getElementById("apiStatus");
const debugToggle = document.getElementById("debugToggle");
const debugCrops = document.getElementById("debugCrops");
const eyeCropImg = document.getElementById("eyeCropImg");
const mouthCropImg = document.getElementById("mouthCropImg");
const hudDot = document.getElementById("hudDot");
const hudText = document.getElementById("hudText");
const needleGroup = document.getElementById("needleGroup");
const gaugeArc = document.getElementById("gaugeArc");
const gaugeValue = document.getElementById("gaugeValue");

// --- new: session stats elements ---
const sessionTimeEl = document.getElementById("sessionTime");
const frameCountEl = document.getElementById("frameCount");
const alertRateEl = document.getElementById("alertRate");

// --- new: theme toggle element ---
const themeToggle = document.getElementById("themeToggle");

const GAUGE_ARC_LENGTH = 270; // matches stroke-dasharray in CSS

debugToggle.addEventListener("change", () => {
  debugCrops.style.display = debugToggle.checked ? "flex" : "none";
});

let stream = null;
let intervalId = null;
let drowsyStreak = 0;
let eventCount = 0;
let currentScore = 100;

// --- new: session stats state ---
let sessionTimerId = null;
let sessionStartTime = null;
let frameCount = 0;

// --- simple beep using Web Audio API, no external file needed ---
function playBeep() {
  const ctx = new (window.AudioContext || window.webkitAudioContext)();
  const osc = ctx.createOscillator();
  const gain = ctx.createGain();
  osc.type = "sine";
  osc.frequency.value = 1000;
  gain.gain.value = 0.3;
  osc.connect(gain);
  gain.connect(ctx.destination);
  osc.start();
  setTimeout(() => { osc.stop(); ctx.close(); }, 500);
}

function setStatus(text, level) {
  statusBox.textContent = text;
  statusBox.className = "status-strip status-" + level;
}

function setHud(text, mode) {
  hudText.textContent = text;
  hudDot.className = "hud-dot" + (mode ? " " + mode : "");
}

// score: 0 (danger) -> 100 (fully alert). Needle sweeps -90deg to +90deg.
function setGauge(score) {
  currentScore = Math.max(0, Math.min(100, score));
  const angle = (currentScore / 100) * 180 - 90;
  needleGroup.style.transform = `rotate(${angle}deg)`;
  gaugeValue.textContent = Math.round(currentScore);

  const offset = GAUGE_ARC_LENGTH * (1 - currentScore / 100);
  gaugeArc.style.strokeDashoffset = offset;

  let color = "var(--teal)";
  if (currentScore < 35) color = "var(--red)";
  else if (currentScore < 65) color = "var(--amber)";
  gaugeArc.style.stroke = color;
  gaugeValue.style.color = color;
}

// --- new: session stats helpers ---
function formatElapsed(ms) {
  const totalSec = Math.floor(ms / 1000);
  const min = Math.floor(totalSec / 60).toString().padStart(2, "0");
  const sec = (totalSec % 60).toString().padStart(2, "0");
  return `${min}:${sec}`;
}

function updateSessionTime() {
  if (!sessionStartTime) return;
  const elapsed = Date.now() - sessionStartTime;
  sessionTimeEl.textContent = formatElapsed(elapsed);
}

function updateAlertRate() {
  if (frameCount === 0) {
    alertRateEl.textContent = "—";
    return;
  }
  const rate = (eventCount / frameCount) * 100;
  alertRateEl.textContent = `${rate.toFixed(1)}%`;
}

function resetSessionStats() {
  frameCount = 0;
  frameCountEl.textContent = "0";
  sessionTimeEl.textContent = "00:00";
  alertRateEl.textContent = "—";
}

// --- new: theme toggle ---
function applyTheme(isLight) {
  document.body.classList.toggle("light", isLight);
  themeToggle.textContent = isLight ? "☀️" : "🌙";
}

themeToggle.addEventListener("click", () => {
  const isLight = !document.body.classList.contains("light");
  applyTheme(isLight);
});

async function checkApiHealth() {
  try {
    const res = await fetch(`${API_URL}/health`);
    const data = await res.json();
    apiStatusEl.textContent = `api online · ${data.device}`;
  } catch (e) {
    apiStatusEl.textContent = "api offline — start the backend";
  }
}
checkApiHealth();
setGauge(100);
applyTheme(false); // default dark theme

async function startCamera() {
  stream = await navigator.mediaDevices.getUserMedia({ video: true });
  video.srcObject = stream;
  startBtn.disabled = true;
  stopBtn.disabled = false;
  setStatus("Monitoring…", "ok");
  setHud("LIVE", "live");
  intervalId = setInterval(captureAndSend, CAPTURE_INTERVAL_MS);

  // --- new: start session stats ---
  resetSessionStats();
  sessionStartTime = Date.now();
  sessionTimerId = setInterval(updateSessionTime, 1000);
}

function stopCamera() {
  clearInterval(intervalId);
  if (stream) stream.getTracks().forEach(t => t.stop());
  startBtn.disabled = false;
  stopBtn.disabled = true;
  setStatus("Camera off", "idle");
  setHud("STANDBY", "");
  setGauge(100);
  drowsyStreak = 0;

  // --- new: stop session timer ---
  clearInterval(sessionTimerId);
  sessionStartTime = null;
}

function logEvent(reason) {
  eventCount += 1;
  eventCountEl.textContent = eventCount;

  const emptyLi = eventLogEl.querySelector(".log-empty");
  if (emptyLi) emptyLi.remove();

  const li = document.createElement("li");
  const time = new Date().toLocaleTimeString();
  li.innerHTML = `<span>${reason}</span><span class="log-time">${time}</span>`;
  eventLogEl.prepend(li);

  // --- new: update alert rate whenever an event is logged ---
  updateAlertRate();
}

async function captureAndSend() {
  canvas.width = video.videoWidth;
  canvas.height = video.videoHeight;
  canvas.getContext("2d").drawImage(video, 0, 0);

  canvas.toBlob(async (blob) => {
    const formData = new FormData();
    formData.append("file", blob, "frame.jpg");

    try {
      const url = `${API_URL}/predict?debug=${debugToggle.checked}`;
      const res = await fetch(url, { method: "POST", body: formData });
      const data = await res.json();

      // --- new: count every frame checked ---
      frameCount += 1;
      frameCountEl.textContent = frameCount;
      updateAlertRate();

      handleResult(data);
    } catch (e) {
      setStatus("API error — is the backend running?", "warn");
      setHud("NO SIGNAL", "");
    }
  }, "image/jpeg", 0.8);
}

function handleResult(data) {
  if (!data.face_found) {
    eyeResult.textContent = "—";
    mouthResult.textContent = "—";
    setStatus("No face detected", "warn");
    setHud("NO FACE", "");
    drowsyStreak = 0;
    setGauge(currentScore * 0.9 + 100 * 0.1); // drift back toward neutral
    return;
  }

  eyeResult.textContent = `${data.eye_class} · ${(data.eye_confidence * 100).toFixed(0)}%`;
  mouthResult.textContent = `${data.mouth_class} · ${(data.mouth_confidence * 100).toFixed(0)}%`;

  if (data.eye_crop_image) eyeCropImg.src = data.eye_crop_image;
  if (data.mouth_crop_image) mouthCropImg.src = data.mouth_crop_image;

  // score this frame: open eyes + no yawn = high; each problem lowers it
  let frameScore = data.eye_closed ? 25 : 95;
  if (data.is_yawning) frameScore -= 20;
  frameScore = Math.max(0, frameScore);
  setGauge(currentScore * 0.5 + frameScore * 0.5); // smoothed

  drowsyStreak = data.is_drowsy_frame ? drowsyStreak + 1 : 0;

  if (drowsyStreak >= DROWSY_STREAK_THRESHOLD) {
    const reason = data.eye_closed && data.is_yawning
      ? "Eyes closed + Yawning"
      : data.eye_closed ? "Eyes closed" : "Yawning";
    setStatus(`ALARM — ${reason}`, "alarm");
    setHud("ALARM", "alarm");
    playBeep();
    logEvent(reason);
    setGauge(10);
    drowsyStreak = 0; // reset so it doesn't fire every frame while still drowsy
  } else if (data.is_drowsy_frame) {
    setStatus("Monitoring… possible drowsiness", "warn");
    setHud("CAUTION", "");
  } else {
    setStatus("Driver appears alert", "ok");
    setHud("LIVE", "live");
  }
}

startBtn.addEventListener("click", startCamera);
stopBtn.addEventListener("click", stopCamera);