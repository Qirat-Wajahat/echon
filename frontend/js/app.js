const API_URL = "http://127.0.0.1:8000/analyze";

// ---------- Theme toggle ----------
const root = document.documentElement;
const themeToggle = document.getElementById("themeToggle");
const sunIcon = document.getElementById("sunIcon");
const moonIcon = document.getElementById("moonIcon");

function applyTheme(theme) {
  root.setAttribute("data-theme", theme);
  sunIcon.style.display = theme === "light" ? "block" : "none";
  moonIcon.style.display = theme === "dark" ? "block" : "none";
  localStorage.setItem("echora-theme", theme);
}
applyTheme(localStorage.getItem("echora-theme") || "light");

themeToggle.onclick = () => {
  const current = root.getAttribute("data-theme");
  applyTheme(current === "light" ? "dark" : "light");
};

// ---------- Emotion colors (theme-aware) ----------
function emotionColors() {
  const theme = root.getAttribute("data-theme");
  return theme === "light"
    ? {
        happy: "#C4A071",
        excited: "#A76D5E",
        calm: "#98A086",
        sad: "#7C8A99",
        angry: "#8B4A3D",
        fearful: "#6B5644",
        surprised: "#C9A87E",
        neutral: "#A99A85",
        disgust: "#8B7355",
      }
    : {
        happy: "#E8D1A7",
        excited: "#C97B4A",
        calm: "#A47A3B",
        sad: "#8CA3B0",
        angry: "#B04A2A",
        fearful: "#6E4A2E",
        surprised: "#D9B87A",
        neutral: "#B7A87C",
        disgust: "#8C6B3E",
      };
}

// ---------- Screen navigation ----------
function showScreen(id) {
  document
    .querySelectorAll(".screen")
    .forEach((s) => s.classList.remove("active"));
  document.getElementById(id).classList.add("active");
}

// ---------- Decorative analyzing waveform ----------
function drawStaticWave(svgId, barCount) {
  const svg = document.getElementById(svgId);
  const width = svg.clientWidth || 420;
  const height = svg.clientHeight || 80;
  svg.setAttribute("viewBox", `0 0 ${width} ${height}`);
  const barWidth = width / barCount;
  let bars = "";
  const color = getComputedStyle(root).getPropertyValue("--accent").trim();
  for (let i = 0; i < barCount; i++) {
    const h = 6 + Math.random() * (height - 12);
    const y = (height - h) / 2;
    bars += `<rect x="${i * barWidth + 1}" y="${y}" width="${barWidth - 2}" height="${h}" rx="2" fill="${color}"/>`;
  }
  svg.innerHTML = bars;
}

// ---------- Recording state ----------
let mediaRecorder,
  audioChunks = [],
  audioBlob = null;
let audioContext, analyser, sourceNode, animationId;
let recordStartTime, timerInterval;
let isRecording = false;
let isStarting = false;

const micBtn = document.getElementById("micBtn");
const micIcon = document.getElementById("micIcon");
const stopIcon = document.getElementById("stopIcon");
const micWrap = document.querySelector(".mic-wrap");
const micHint = document.getElementById("micHint");
const micTimer = document.getElementById("micTimer");
const liveWave = document.getElementById("liveWave");
const heroSub = document.getElementById("heroSub");

micBtn.onclick = () => {
  console.log("Mic button clicked. isRecording =", isRecording);
  if (!isRecording && !isStarting) startRecording();
  else stopRecording();
};

async function startRecording() {
  console.log("startRecording() called");

  isStarting = true;

  if (!navigator.mediaDevices || !navigator.mediaDevices.getUserMedia) {
    console.error("getUserMedia is not available in this browser/context.");
    alert(
      "Microphone access isn't available. Check that you're on http://127.0.0.1:5500 (not file://) and using a modern browser.",
    );
    isStarting = false;
    return;
  }

  let stream;
  try {
    stream = await navigator.mediaDevices.getUserMedia({ audio: true });
    console.log("Got microphone stream:", stream);
  } catch (err) {
    console.error("getUserMedia failed:", err.name, err.message);
    alert("Microphone error: " + err.name + " — " + err.message);
    isStarting = false;
    return;
  }

  if (!window.MediaRecorder) {
    stream.getTracks().forEach((track) => track.stop());
    alert("Audio recording is not supported by this browser.");
    isStarting = false;
    return;
  }

  mediaRecorder = new MediaRecorder(stream);
  audioChunks = [];
  mediaRecorder.ondataavailable = (e) => audioChunks.push(e.data);
  mediaRecorder.onstop = () => {
    audioBlob = new Blob(audioChunks, { type: "audio/webm" });
    startAnalysis(); // auto-send on stop, no extra click
  };
  mediaRecorder.start();
  setupLiveWaveform(stream);

  isRecording = true;
  isStarting = false;
  micWrap.classList.add("recording");
  micIcon.style.display = "none";
  stopIcon.style.display = "block";
  micHint.textContent = "Listening... tap to stop";
  heroSub.style.opacity = "0.4";
  micTimer.classList.add("visible");
  liveWave.classList.add("visible");

  recordStartTime = Date.now();
  timerInterval = setInterval(updateTimer, 200);
}

function stopRecording() {
  if (!mediaRecorder || mediaRecorder.state === "inactive") return;

  mediaRecorder.stop();
  mediaRecorder.stream.getTracks().forEach((t) => t.stop());
  if (animationId) cancelAnimationFrame(animationId);
  if (audioContext) {
    audioContext.close();
    audioContext = null;
  }

  isRecording = false;
  micWrap.classList.remove("recording");
  micIcon.style.display = "block";
  stopIcon.style.display = "none";
  micHint.textContent = "Processing...";
  clearInterval(timerInterval);
}

function updateTimer() {
  const elapsed = Math.floor((Date.now() - recordStartTime) / 1000);
  const mins = String(Math.floor(elapsed / 60)).padStart(2, "0");
  const secs = String(elapsed % 60).padStart(2, "0");
  micTimer.textContent = `${mins}:${secs}`;
}

function setupLiveWaveform(stream) {
  const canvas = liveWave;
  canvas.width = canvas.offsetWidth * 2 || 800;
  canvas.height = canvas.offsetHeight * 2 || 180;
  const ctx = canvas.getContext("2d");

  audioContext = new (window.AudioContext || window.webkitAudioContext)();
  analyser = audioContext.createAnalyser();
  analyser.fftSize = 256;
  sourceNode = audioContext.createMediaStreamSource(stream);
  sourceNode.connect(analyser);

  const bufferLength = analyser.frequencyBinCount;
  const dataArray = new Uint8Array(bufferLength);
  const accent = getComputedStyle(root).getPropertyValue("--accent").trim();
  const highlight = getComputedStyle(root)
    .getPropertyValue("--highlight")
    .trim();

  function draw() {
    animationId = requestAnimationFrame(draw);
    analyser.getByteFrequencyData(dataArray);
    ctx.clearRect(0, 0, canvas.width, canvas.height);
    const barWidth = canvas.width / bufferLength;
    for (let i = 0; i < bufferLength; i++) {
      const barHeight = (dataArray[i] / 255) * canvas.height * 0.8;
      ctx.fillStyle = i % 2 === 0 ? highlight : accent;
      ctx.fillRect(
        i * barWidth,
        (canvas.height - barHeight) / 2,
        barWidth - 2,
        barHeight,
      );
    }
  }
  draw();
}

function resetLanding() {
  micTimer.textContent = "00:00";
  micTimer.classList.remove("visible");
  liveWave.classList.remove("visible");
  micHint.textContent = "Tap to speak";
  heroSub.style.opacity = "1";
  audioBlob = null;
}

// ---------- Analysis flow ----------
let analyzeWaveInterval;

async function startAnalysis() {
  showScreen("analyzing");
  drawStaticWave("analyzeWave", 40);
  analyzeWaveInterval = setInterval(
    () => drawStaticWave("analyzeWave", 40),
    200,
  );

  const steps = ["step1", "step2", "step3", "step4", "step5"];
  let i = 0;

  function advanceStep() {
    if (i > 0)
      document.getElementById(steps[i - 1]).classList.replace("active", "done");
    if (i < steps.length) {
      document.getElementById(steps[i]).classList.add("active");
      i++;
    }
  }
  advanceStep();
  const stepInterval = setInterval(() => {
    if (i < steps.length) advanceStep();
  }, 900);

  const formData = new FormData();
  formData.append("file", audioBlob, "recording.webm");

  try {
    const response = await fetch(API_URL, { method: "POST", body: formData });
    const data = await response.json();
    clearInterval(stepInterval);
    clearInterval(analyzeWaveInterval);
    steps.forEach((s) =>
      document.getElementById(s).classList.replace("active", "done"),
    );
    setTimeout(() => renderResults(data), 400);
  } catch (err) {
    clearInterval(stepInterval);
    clearInterval(analyzeWaveInterval);
    alert(
      "Couldn't reach the analysis server. Is the backend running?\n" + err,
    );
    resetLanding();
    showScreen("landing");
  }
}

function topEntry(obj) {
  return Object.entries(obj).sort((a, b) => b[1] - a[1])[0];
}

function languageName(code) {
  const names = { en: "English", ur: "Urdu" };
  return names[code] || code || "Unknown";
}

function renderVocalProfile(profile) {
  const labels = {
    pitch: "Pitch",
    energy: "Energy",
    speech_rate: "Speech Rate",
    voice_variation: "Voice Variation",
    pauses: "Pauses",
  };
  const container = document.getElementById("vocalProfileContainer");
  container.innerHTML = "";
  Object.entries(profile).forEach(([key, data]) => {
    container.innerHTML += `
      <div class="vocal-row">
        <div class="vocal-label"><span>${labels[key] || key}</span><span>${data.value} ${data.unit}</span></div>
        <div class="vocal-track"><div class="vocal-marker" style="left:${data.percent}%"></div></div>
      </div>`;
  });
}

function renderResults(data) {
  document.getElementById("finalEmotion").textContent = data.final_emotion;
  document.getElementById("finalConfidence").textContent =
    `${Math.round(data.final_confidence * 100)}% confidence`;

  const [voiceLabel, voiceScore] = topEntry(data.audio_emotions);
  const [textLabel, textScore] = topEntry(data.text_emotions);
  document.getElementById("voiceTop").textContent =
    `${voiceLabel} — ${Math.round(voiceScore * 100)}%`;
  document.getElementById("textTop").textContent =
    `${textLabel} — ${Math.round(textScore * 100)}%`;
  document.getElementById("textConfidence").textContent =
    `${Math.round(textScore * 100)}% confidence`;
  document.getElementById("languageValue").textContent = languageName(data.language);

  document.getElementById("transcriptBox").textContent = `"${data.transcript}"`;

  renderVocalProfile(data.vocal_profile);

  const colors = emotionColors();
  const bars = Object.entries(data.fused_emotions).sort((a, b) => b[1] - a[1]);
  const container = document.getElementById("barsContainer");
  container.innerHTML = "";
  bars.forEach(([label, score]) => {
    const pct = Math.round(score * 100);
    const color = colors[label] || "var(--accent)";
    container.innerHTML += `
      <div class="bar-row">
        <div class="bar-label"><span>${label}</span><span>${pct}%</span></div>
        <div class="bar-track"><div class="bar-fill" style="width:${pct}%; background:${color}"></div></div>
      </div>`;
  });

  showScreen("results");
}

document.getElementById("againBtn").onclick = () => {
  resetLanding();
  showScreen("landing");
};
