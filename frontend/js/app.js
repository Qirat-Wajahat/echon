const API_URL = "http://127.0.0.1:8000/analyze";
const CHAT_API_URL = "http://127.0.0.1:8000/chat";
const STORAGE_KEY = "echora-chats";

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
  renderInbox();
  renderThread();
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

function emotionColor(emotion) {
  return emotionColors()[emotion] || "var(--text-secondary)";
}

// ---------- Screen navigation ----------
function showScreen(id) {
  document
    .querySelectorAll(".screen")
    .forEach((s) => s.classList.remove("active"));
  document.getElementById(id).classList.add("active");
  document.body.classList.toggle("in-chat", id === "chat");
}

// ---------- Chat storage ----------
// Chats live only in this browser. Audio is never stored; recordings can be
// replayed only during the session that captured them.
let chats = loadChats();
let currentChatId = null;
const audioUrls = new Map();

function loadChats() {
  try {
    const saved = JSON.parse(localStorage.getItem(STORAGE_KEY)) || [];
    // A reload interrupts any request that was still in flight.
    saved.forEach((chat) =>
      chat.messages.forEach((msg) => {
        if (msg.status === "pending") {
          msg.status = "error";
          msg.error = "Analysis was interrupted.";
        }
      }),
    );
    return saved;
  } catch {
    return [];
  }
}

function saveChats() {
  try {
    localStorage.setItem(STORAGE_KEY, JSON.stringify(chats));
  } catch {
    // Storage full or blocked: the conversation still works for this session.
  }
}

function newId() {
  return Date.now().toString(36) + Math.random().toString(36).slice(2, 7);
}

function getChat(id) {
  return chats.find((c) => c.id === id);
}

function createChat() {
  const chat = { id: newId(), title: null, createdAt: Date.now(), updatedAt: Date.now(), messages: [] };
  chats.unshift(chat);
  saveChats();
  return chat;
}

function chatTitle(chat) {
  if (chat.title) return chat.title;
  const first = chat.messages.find((m) => m.role === "user" && m.text);
  if (first) return first.text.length > 42 ? `${first.text.slice(0, 42)}…` : first.text;
  return "New conversation";
}

function relativeTime(ts) {
  const diff = (Date.now() - ts) / 1000;
  if (diff < 60) return "just now";
  if (diff < 3600) return `${Math.floor(diff / 60)}m ago`;
  if (diff < 86400) return `${Math.floor(diff / 3600)}h ago`;
  return new Date(ts).toLocaleDateString(undefined, { month: "short", day: "numeric" });
}

function escapeHtml(text) {
  const div = document.createElement("div");
  div.textContent = text;
  return div.innerHTML;
}

// ---------- Recording ----------
let mediaRecorder,
  audioChunks = [];
let audioContext, analyser, sourceNode, animationId;
let recordStartTime, timerInterval;
let isRecording = false;
let isStarting = false;
let activeRecorder = null;
const MAX_RECORDING_SECONDS = 60;

const heroSub = document.getElementById("heroSub");

const landingRecorder = {
  btn: document.getElementById("micBtn"),
  wrap: document.getElementById("micWrap"),
  hint: document.getElementById("micHint"),
  timer: document.getElementById("micTimer"),
  wave: document.getElementById("liveWave"),
  idleHint: "Tap to speak",
  onComplete: (blob) => {
    const chat = createChat();
    openChat(chat.id);
    sendVoiceMessage(chat.id, blob);
  },
};

const composerRecorder = {
  btn: document.getElementById("composerMicBtn"),
  wrap: document.getElementById("composerMicWrap"),
  hint: document.getElementById("composerHint"),
  timer: document.getElementById("composerTimer"),
  wave: document.getElementById("composerWave"),
  idleHint: "Tap the mic to reply",
  onComplete: (blob) => sendVoiceMessage(currentChatId, blob),
};

[landingRecorder, composerRecorder].forEach((rec) => {
  rec.btn.onclick = () => {
    if (!isRecording && !isStarting) startRecording(rec);
    else if (activeRecorder === rec) stopRecording();
  };
});

async function startRecording(rec) {
  isStarting = true;

  if (!navigator.mediaDevices || !navigator.mediaDevices.getUserMedia) {
    alert(
      "Microphone access isn't available. Check that you're on http://127.0.0.1:5500 (not file://) and using a modern browser.",
    );
    isStarting = false;
    return;
  }

  let stream;
  try {
    stream = await navigator.mediaDevices.getUserMedia({ audio: true });
  } catch (err) {
    console.error("getUserMedia failed:", err.name, err.message);
    const microphoneMessages = {
      NotAllowedError: "Microphone access was denied. Allow microphone access and try again.",
      NotFoundError: "No microphone was found. Connect a microphone and try again.",
      NotReadableError: "The microphone is busy or unavailable. Close other recording apps and try again.",
    };
    alert(microphoneMessages[err.name] || "Microphone recording failed. Please try again.");
    isStarting = false;
    return;
  }

  if (!window.MediaRecorder) {
    stream.getTracks().forEach((track) => track.stop());
    alert("Audio recording is not supported by this browser.");
    isStarting = false;
    return;
  }

  activeRecorder = rec;
  mediaRecorder = new MediaRecorder(stream);
  audioChunks = [];
  mediaRecorder.ondataavailable = (e) => audioChunks.push(e.data);
  mediaRecorder.onstop = () => {
    const blob = new Blob(audioChunks, { type: "audio/webm" });
    resetRecorderUi(rec);
    rec.onComplete(blob); // auto-send on stop, no extra click
  };
  mediaRecorder.start();

  isRecording = true;
  isStarting = false;
  rec.wrap.classList.add("recording");
  rec.hint.textContent = "Listening... tap to stop";
  if (rec === landingRecorder) heroSub.style.opacity = "0.4";
  rec.timer.textContent = "00:00";
  rec.timer.classList.add("visible");
  rec.wave.classList.add("visible");
  setupLiveWaveform(stream, rec.wave);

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
  activeRecorder.wrap.classList.remove("recording");
  clearInterval(timerInterval);
}

function resetRecorderUi(rec) {
  rec.timer.classList.remove("visible");
  rec.wave.classList.remove("visible");
  rec.hint.textContent = rec.idleHint;
  if (rec === landingRecorder) heroSub.style.opacity = "1";
  activeRecorder = null;
}

function updateTimer() {
  const elapsed = Math.floor((Date.now() - recordStartTime) / 1000);
  if (elapsed >= MAX_RECORDING_SECONDS && isRecording) {
    stopRecording();
    return;
  }
  const mins = String(Math.floor(elapsed / 60)).padStart(2, "0");
  const secs = String(elapsed % 60).padStart(2, "0");
  activeRecorder.timer.textContent = `${mins}:${secs}`;
}

function setupLiveWaveform(stream, canvas) {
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

// ---------- Sending a voice message ----------
const PENDING_STEPS = [
  "Extracting voice characteristics",
  "Transcribing speech",
  "Understanding sentiment",
  "Combining emotional signals",
];
const TEXT_PENDING_STEPS = [
  "Understanding your message",
  "Considering the conversation",
  "Preparing a response",
];

async function sendVoiceMessage(chatId, blob, existingMsg = null) {
  const chat = getChat(chatId);
  if (!chat) return;

  const msg = existingMsg || { id: newId(), role: "user", text: "", createdAt: Date.now() };
  msg.status = "pending";
  delete msg.error;
  if (!existingMsg) {
    chat.messages.push(msg);
    audioUrls.set(msg.id, URL.createObjectURL(blob));
  }
  chat.updatedAt = Date.now();
  saveChats();
  renderInbox();
  renderThread();

  const formData = new FormData();
  formData.append("file", blob, "recording.webm");
  formData.append("history", JSON.stringify(conversationHistory(chat, msg)));
  // "auto" lets the server detect English or Urdu; it never forces Urdu.
  formData.append("spoken_language", spokenLanguage());

  try {
    const response = await fetch(API_URL, { method: "POST", body: formData });
    const data = await parseApiResponse(response);
    if (!response.ok) throw new ApiRequestError(data);

    msg.status = "done";
    msg.text = data.transcript || "";
    msg.analysis = data;
    chat.messages.push({
      id: newId(),
      role: "bot",
      text: data.response || "I’m here to listen.",
      createdAt: Date.now(),
    });
  } catch (err) {
    msg.status = "error";
    msg.error = requestErrorMessage(err);
  }
  chat.updatedAt = Date.now();
  saveChats();
  renderInbox();
  if (chatId === currentChatId) renderThread();
}

// Earlier turns before `upTo`, oldest first: each analyzed message's text,
// emotion, the reply strategy ECHON used, and ECHON's reply. The strategy lets
// the backend avoid re-raising a voice/text difference the user already
// answered; the text gives the reply model conversational context.
const HISTORY_TURNS = 10;
function conversationHistory(chat, upTo) {
  const turns = [];
  const end = chat.messages.indexOf(upTo);
  chat.messages.slice(0, end).forEach((m, i, list) => {
    if (m.role !== "user" || m.status !== "done") return;
    const reply = list[i + 1]?.role === "bot" ? list[i + 1].text : "";
    turns.push({
      emotion: m.analysis?.final_emotion || m.analysis?.text_top_emotion || null,
      response: reply,
      text: m.text || "",
      strategy: m.analysis?.response_strategy || null,
    });
  });
  return turns.slice(-HISTORY_TURNS);
}

function retryMessage(msgId) {
  const chat = getChat(currentChatId);
  const msg = chat?.messages.find((m) => m.id === msgId);
  if (msg?.text && !audioUrls.has(msgId)) {
    sendTextMessage(chat.id, msg.text, msg);
    return;
  }
  const url = audioUrls.get(msgId);
  if (!msg || !url) return;
  fetch(url)
    .then((r) => r.blob())
    .then((blob) => sendVoiceMessage(chat.id, blob, msg));
}

function hasPending(chat) {
  return chat?.messages.some((m) => m.status === "pending");
}

class ApiRequestError extends Error {
  constructor(payload) {
    super(payload?.error?.message || "The server rejected the request.");
    this.code = payload?.error?.code || "request_failed";
    this.requestId = payload?.error?.request_id;
  }
}

class MalformedResponseError extends Error {
  constructor(status) {
    super(`The server returned an invalid response (${status}).`);
    this.code = "malformed_response";
  }
}

async function parseApiResponse(response) {
  try {
    return await response.json();
  } catch {
    throw new MalformedResponseError(response.status);
  }
}

function requestErrorMessage(error) {
  const code = error instanceof ApiRequestError || error instanceof MalformedResponseError
    ? error.code
    : "network_error";
  const messages = {
    missing_file: "No recording was captured.",
    upload_too_large: "The recording is too large. Keep it under 10 MB.",
    recording_too_long: "The recording is too long. Keep it under 60 seconds.",
    unsupported_media_type: "This recording format is not supported.",
    empty_upload: "The recording was empty.",
    invalid_history: "The conversation history couldn't be read. Try starting a new conversation.",
    empty_message: "Type a message before sending it.",
    chat_failed: "The message could not be analyzed.",
    invalid_audio: "The audio could not be decoded.",
    conversion_timeout: "Audio processing took too long. Try a shorter recording.",
    analysis_failed: "The audio could not be analyzed.",
    malformed_response: "The server returned an invalid response.",
    network_error: "The analysis server could not be reached.",
  };
  const requestId = error.requestId ? ` (Request ID: ${error.requestId})` : "";
  return `${messages[code] || error.message || "Something went wrong."}${requestId}`;
}

// ---------- Inbox ----------
const inboxList = document.getElementById("inboxList");
const inbox = document.getElementById("inbox");
const openInboxBtn = document.getElementById("openInboxBtn");
const startTextChatBtn = document.getElementById("startTextChatBtn");

function userMoods(chat) {
  return chat.messages
    .filter((m) => m.role === "user" && m.status === "done")
    .map((m) => m.analysis?.final_emotion || m.analysis?.text_top_emotion || null);
}

function renderInbox() {
  openInboxBtn.hidden = chats.length === 0;
  openInboxBtn.textContent = `Your conversations (${chats.length})`;

  inboxList.innerHTML = "";
  if (!chats.length) {
    inboxList.innerHTML = `<li class="inbox-empty">No conversations yet.</li>`;
    return;
  }
  [...chats]
    .sort((a, b) => b.updatedAt - a.updatedAt)
    .forEach((chat) => {
      const li = document.createElement("li");
      li.className = "inbox-item" + (chat.id === currentChatId ? " active" : "");
      const dots = userMoods(chat)
        .slice(-8)
        .map((e) => `<span class="mood-dot" style="background:${emotionColor(e)}"></span>`)
        .join("");
      li.innerHTML = `
        <button class="inbox-open" type="button">
          <span class="inbox-item-title" dir="auto">${escapeHtml(chatTitle(chat))}</span>
          <span class="inbox-item-meta">
            <span class="inbox-dots">${dots}</span>
            <span>${hasPending(chat) ? "analyzing…" : relativeTime(chat.updatedAt)}</span>
          </span>
        </button>
        <button class="inbox-delete" type="button" aria-label="Delete conversation" title="Delete">
          <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.7"><path d="M6 6l12 12M18 6L6 18"/></svg>
        </button>`;
      li.querySelector(".inbox-open").onclick = () => openChat(chat.id);
      li.querySelector(".inbox-delete").onclick = () => deleteChat(chat.id);
      inboxList.appendChild(li);
    });
}

function openChat(id) {
  currentChatId = id;
  closePop();
  inbox.classList.remove("open");
  showScreen("chat");
  renderInbox();
  renderThread();
}

function deleteChat(id) {
  const chat = getChat(id);
  if (!chat || hasPending(chat)) return;
  if (!confirm(`Delete "${chatTitle(chat)}"? This cannot be undone.`)) return;
  chat.messages.forEach((m) => {
    if (audioUrls.has(m.id)) URL.revokeObjectURL(audioUrls.get(m.id));
    audioUrls.delete(m.id);
  });
  chats = chats.filter((c) => c.id !== id);
  saveChats();
  if (currentChatId === id) {
    currentChatId = null;
    if (chats.length) openChat(chats[0].id);
    else showScreen("landing");
  }
  renderInbox();
}

document.getElementById("newChatBtn").onclick = () => {
  if (isRecording) return;
  currentChatId = null;
  closePop();
  showScreen("landing");
};

startTextChatBtn.onclick = () => {
  const chat = createChat();
  openChat(chat.id);
  chatInput.focus();
};

openInboxBtn.onclick = () => {
  const latest = [...chats].sort((a, b) => b.updatedAt - a.updatedAt)[0];
  if (latest) openChat(latest.id);
};

document.getElementById("inboxToggle").onclick = () => inbox.classList.toggle("open");

// ---------- Thread ----------
const thread = document.getElementById("thread");
const threadTitle = document.getElementById("threadTitle");
const moodStrip = document.getElementById("moodStrip");
const chatInput = document.getElementById("chatInput");
const sendMessageBtn = document.getElementById("sendMessageBtn");
let pendingStepInterval;

chatInput.addEventListener("input", updateTextComposer);
chatInput.addEventListener("keydown", (event) => {
  if (
    event.key === "Enter" &&
    !event.shiftKey &&
    !event.isComposing &&
    event.keyCode !== 229
  ) {
    event.preventDefault();
    sendTextMessage(currentChatId, chatInput.value);
  }
});
sendMessageBtn.addEventListener("click", () => {
  sendTextMessage(currentChatId, chatInput.value);
});

function updateTextComposer() {
  sendMessageBtn.disabled = hasPending(getChat(currentChatId)) || !chatInput.value.trim();
}

async function sendTextMessage(chatId, text, existingMsg = null) {
  const message = (existingMsg ? existingMsg.text : text).trim();
  if (!message) return;

  let chat = getChat(chatId);
  if (!chat) {
    chat = createChat();
    chatId = chat.id;
    openChat(chatId);
  }
  if (hasPending(chat)) return;

  const msg = existingMsg || {
    id: newId(),
    role: "user",
    text: message,
    kind: "text",
    createdAt: Date.now(),
  };
  msg.status = "pending";
  delete msg.error;
  if (!existingMsg) {
    chat.messages.push(msg);
    chatInput.value = "";
  }
  chat.updatedAt = Date.now();
  saveChats();
  renderInbox();
  if (chatId === currentChatId) renderThread();
  updateTextComposer();

  try {
    const response = await fetch(CHAT_API_URL, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        message: msg.text,
        history: conversationHistory(chat, msg),
      }),
    });
    const data = await parseApiResponse(response);
    if (!response.ok) throw new ApiRequestError(data);

    msg.status = "done";
    msg.analysis = data;
    chat.messages.push({
      id: newId(),
      role: "bot",
      text: data.response || "I’m here to listen.",
      createdAt: Date.now(),
    });
  } catch (err) {
    msg.status = "error";
    msg.error = requestErrorMessage(err);
  }
  chat.updatedAt = Date.now();
  saveChats();
  renderInbox();
  if (chatId === currentChatId) renderThread();
  updateTextComposer();
}

function renderThread() {
  const chat = getChat(currentChatId);
  if (!chat) return;
  closePop();

  threadTitle.textContent = chatTitle(chat);
  threadTitle.dir = "auto";
  moodStrip.innerHTML = chat.messages
    .filter((m) => m.role === "user" && m.status === "done")
    .map((m) => {
      const e = m.analysis?.final_emotion || m.analysis?.text_top_emotion;
      return `<button class="mood-dot" type="button" data-msg="${m.id}" title="${e || "unavailable"}" style="background:${emotionColor(e)}"></button>`;
    })
    .join("");
  moodStrip.querySelectorAll("button").forEach((dot) => {
    dot.onclick = () => {
      const bubble = thread.querySelector(`[data-msg-id="${dot.dataset.msg}"] .bubble`);
      bubble?.scrollIntoView({ behavior: "smooth", block: "center" });
      bubble?.classList.add("flash");
      setTimeout(() => bubble?.classList.remove("flash"), 1200);
    };
  });

  thread.innerHTML = "";
  chat.messages.forEach((msg) => thread.appendChild(renderMessage(msg)));
  thread.scrollTop = thread.scrollHeight;

  const busy = hasPending(chat);
  chatInput.disabled = busy;
  composerRecorder.btn.disabled = busy && !isRecording;
  sendMessageBtn.disabled = busy || !chatInput.value.trim();
  if (!isRecording) {
    composerRecorder.hint.textContent = busy ? "Analyzing your last message…" : composerRecorder.idleHint;
  }

  clearInterval(pendingStepInterval);
  if (busy) {
    const pending = chat.messages.find((msg) => msg.status === "pending");
    const steps = pending?.kind === "text" ? TEXT_PENDING_STEPS : PENDING_STEPS;
    let step = 0;
    pendingStepInterval = setInterval(() => {
      const label = thread.querySelector(".pending-step");
      if (!label) return clearInterval(pendingStepInterval);
      step = Math.min(step + 1, steps.length - 1);
      label.textContent = steps[step];
    }, 1400);
  }
}

function renderMessage(msg) {
  const row = document.createElement("div");
  row.className = `msg msg-${msg.role}`;
  row.dataset.msgId = msg.id;

  if (msg.role === "bot") {
    row.innerHTML = `<div class="bubble" dir="auto">${escapeHtml(msg.text)}</div>`;
    return row;
  }

  if (msg.status === "pending") {
    const steps = msg.kind === "text" ? TEXT_PENDING_STEPS : PENDING_STEPS;
    row.innerHTML = `
      <div class="bubble bubble-pending">
        ${msg.text ? `<div class="bubble-text" dir="auto">${escapeHtml(msg.text)}</div>` : ""}
        <span class="typing"><i></i><i></i><i></i></span>
        <span class="pending-step">${steps[0]}</span>
      </div>`;
    return row;
  }

  if (msg.status === "error") {
    const canRetry = audioUrls.has(msg.id) || Boolean(msg.text);
    row.innerHTML = `
      <div class="bubble bubble-error">
        ${msg.text ? `<div class="bubble-text" dir="auto">${escapeHtml(msg.text)}</div>` : ""}
        <div>${escapeHtml(msg.error || "Something went wrong.")}</div>
        ${canRetry ? `<button class="retry-btn" type="button">Try again</button>` : ""}
      </div>`;
    row.querySelector(".retry-btn")?.addEventListener("click", () => retryMessage(msg.id));
    return row;
  }

  const emotion = msg.analysis?.final_emotion || msg.analysis?.text_top_emotion;
  const score = msg.analysis?.final_confidence ?? msg.analysis?.text_confidence;
  const audioUrl = audioUrls.get(msg.id);
  row.innerHTML = `
    <div class="bubble" tabindex="0" aria-haspopup="dialog">
      <div class="bubble-text ${msg.text ? "" : "muted"}" dir="auto">${msg.text ? escapeHtml(msg.text) : "No speech detected"}</div>
      ${audioUrl ? `<button class="play-btn" type="button" aria-label="Play recording"><svg viewBox="0 0 24 24" fill="currentColor"><path d="M8 5v14l11-7z"/></svg></button>` : ""}
      <span class="msg-tag" style="--tag:${emotionColor(emotion)}">
        <span class="tag-dot"></span>${emotion || "unclear"}${score == null ? "" : ` · ${Math.round(score * 100)}%`}
      </span>
    </div>`;

  const bubble = row.querySelector(".bubble");
  attachPopover(bubble, msg);
  row.querySelector(".play-btn")?.addEventListener("click", (e) => {
    e.stopPropagation();
    playRecording(audioUrl, e.currentTarget);
  });
  return row;
}

let currentAudio = null;
function playRecording(url, button) {
  if (currentAudio) {
    currentAudio.pause();
    document.querySelectorAll(".play-btn.playing").forEach((b) => b.classList.remove("playing"));
    if (currentAudio.src === url) {
      currentAudio = null;
      return;
    }
  }
  currentAudio = new Audio(url);
  button.classList.add("playing");
  currentAudio.onended = () => {
    button.classList.remove("playing");
    currentAudio = null;
  };
  currentAudio.play();
}

// ---------- Hover summary ----------
const pop = document.getElementById("msgPop");
const popMore = document.getElementById("popMore");
let popMsg = null;
let popAnchor = null;
let showTimer, hideTimer;

function attachPopover(bubble, msg) {
  bubble.addEventListener("mouseenter", () => {
    clearTimeout(hideTimer);
    clearTimeout(showTimer);
    showTimer = setTimeout(() => openPop(msg, bubble), 280);
  });
  bubble.addEventListener("mouseleave", () => {
    clearTimeout(showTimer);
    hideTimer = setTimeout(closePop, 220);
  });
  // Click / tap / keyboard open it immediately (no hover on touch screens).
  bubble.addEventListener("click", (e) => {
    e.stopPropagation();
    if (popAnchor === bubble) closePop();
    else openPop(msg, bubble);
  });
  bubble.addEventListener("keydown", (e) => {
    if (e.key === "Enter" || e.key === " ") {
      e.preventDefault();
      openPop(msg, bubble);
    }
  });
}

pop.addEventListener("mouseenter", () => clearTimeout(hideTimer));
pop.addEventListener("mouseleave", () => {
  hideTimer = setTimeout(closePop, 220);
});
pop.addEventListener("click", (e) => e.stopPropagation());
document.addEventListener("click", closePop);
document.addEventListener("keydown", (e) => {
  if (e.key === "Escape") closePop();
});
thread.addEventListener("scroll", closePop);
window.addEventListener("resize", closePop);

function openPop(msg, bubble) {
  const data = msg.analysis;
  if (!data) return;
  popAnchor?.classList.remove("pop-open");
  popMsg = msg;
  popAnchor = bubble;
  bubble.classList.add("pop-open");

  const emotion = data.final_emotion;
  document.getElementById("popDot").style.background = emotionColor(emotion);
  document.getElementById("popEmotion").textContent = emotion || "Unclear";
  document.getElementById("popScore").textContent =
    data.final_confidence == null ? "" : `${Math.round(data.final_confidence * 100)}%`;
  document.getElementById("popSummary").textContent = toneSummary(data);
  popMore.hidden = !data.final_emotion && !data.fused_emotions;

  const voice = data.audio_top_emotion || "unavailable";
  const words = data.text_top_emotion || "unavailable";
  document.getElementById("popSignals").innerHTML = `
    <span><b>Voice</b> ${escapeHtml(voice)}</span>
    <span><b>Words</b> ${escapeHtml(words)}</span>`;

  const top = Object.entries(data.fused_emotions || data.text_emotions || {})
    .sort((a, b) => b[1] - a[1])
    .slice(0, 3);
  document.getElementById("popBars").innerHTML = top
    .map(([label, value]) => {
      const pct = Math.round(value * 100);
      return `
        <div class="pop-bar">
          <span>${label}</span>
          <div class="bar-track"><div class="bar-fill" style="width:${pct}%;background:${emotionColor(label)}"></div></div>
          <span>${pct}%</span>
        </div>`;
    })
    .join("");

  pop.hidden = false;
  positionPop(bubble);
}

function positionPop(bubble) {
  const rect = bubble.getBoundingClientRect();
  const margin = 12;
  const popRect = pop.getBoundingClientRect();
  let top = rect.bottom + 16; // clear the emotion tag hanging off the bubble
  if (top + popRect.height > window.innerHeight - margin) {
    top = Math.max(margin, rect.top - popRect.height - 8);
  }
  const left = Math.min(
    Math.max(margin, rect.right - popRect.width),
    window.innerWidth - popRect.width - margin,
  );
  pop.style.top = `${top}px`;
  pop.style.left = `${left}px`;
}

function closePop() {
  clearTimeout(showTimer);
  pop.hidden = true;
  popAnchor?.classList.remove("pop-open");
  popAnchor = null;
  popMsg = null;
}

document.getElementById("popMore").onclick = () => {
  const msg = popMsg;
  closePop();
  if (msg?.analysis) openDetails(msg.analysis);
};

// Plain-language read of one message's tone, built from the analysis fields.
function toneSummary(data) {
  const parts = [];
  const emotion = data.final_emotion || data.text_top_emotion;
  const voice = data.audio_top_emotion;
  const words = data.text_top_emotion;

  if (!emotion) {
    parts.push("There wasn't a clear enough signal to read the emotion here.");
  } else if (data.conflict_type === "voice_text_disagreement" && voice && words) {
    parts.push(`Your words read as ${words}, but your voice sounded ${voice}. Overall this leans ${emotion}.`);
  } else if (data.conflict_type === "none" && voice && words) {
    parts.push(`This came across as ${emotion} — your voice and your words agree.`);
  } else {
    parts.push(`This came across mostly as ${emotion}.`);
  }

  const profile = data.vocal_profile || {};
  const level = (key) => {
    const p = profile[key]?.percent;
    if (p == null) return null;
    return p >= 66 ? "high" : p <= 33 ? "low" : "mid";
  };
  const cues = [];
  const rate = level("speech_rate");
  if (rate === "high") cues.push("spoke quickly");
  if (rate === "low") cues.push("spoke slowly");
  const energy = level("energy");
  if (energy === "high") cues.push("with lots of energy");
  if (energy === "low") cues.push("softly");
  const variation = level("voice_variation");
  if (variation === "high") cues.push("with an expressive, varied pitch");
  if (variation === "low") cues.push("in a fairly flat tone");
  if (level("pauses") === "high") cues.push("pausing often");
  if (cues.length) parts.push(`You ${cues.join(", ")}.`);

  if ((data.audio_quality?.quality_flags || []).length) {
    parts.push("Audio quality was limited, so the voice signal counted for less.");
  }
  return parts.join(" ");
}

// ---------- Full analysis modal ----------
const detailsModal = document.getElementById("detailsModal");
document.getElementById("modalClose").onclick = () => detailsModal.close();
detailsModal.addEventListener("click", (e) => {
  if (e.target === detailsModal) detailsModal.close();
});

function topEntry(obj) {
  return Object.entries(obj || {}).sort((a, b) => b[1] - a[1])[0];
}

function languageName(code) {
  const names = {
    en: "English",
    ur: "Urdu",
    english: "English",
    urdu: "Urdu",
    roman_urdu: "Urdu (English letters)",
    code_switched: "English–Urdu",
    unsupported: "Unsupported language",
    uncertain: "Language not confirmed",
    unknown: "Unknown",
  };
  return names[code] || "Unknown";
}

// Spoken-language choice: "auto" (detect English or Urdu), "en", or "ur".
// Hindi is not an option: it is not a supported ECHON language.
const SPOKEN_LANGUAGE_KEY = "echora-spoken-language";
const spokenLanguageSelects = document.querySelectorAll(".spoken-language-select");

function spokenLanguage() {
  const value = spokenLanguageSelects[0]?.value;
  return ["en", "ur"].includes(value) ? value : "auto";
}

(function initSpokenLanguage() {
  let saved = "auto";
  try { saved = localStorage.getItem(SPOKEN_LANGUAGE_KEY) || "auto"; } catch (_) { /* storage blocked */ }
  if (!["auto", "en", "ur"].includes(saved)) saved = "auto";
  spokenLanguageSelects.forEach((select) => {
    select.value = saved;
    select.addEventListener("change", () => {
      spokenLanguageSelects.forEach((other) => { other.value = select.value; });
      try { localStorage.setItem(SPOKEN_LANGUAGE_KEY, select.value); } catch (_) { /* storage blocked */ }
    });
  });
})();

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
  Object.entries(profile || {}).forEach(([key, data]) => {
    const value = data.value === null ? "Unavailable" : `${data.value} ${data.unit}`;
    const marker = data.percent === null ? "" : `<div class="vocal-marker" style="left:${data.percent}%"></div>`;
    container.innerHTML += `
      <div class="vocal-row">
        <div class="vocal-label"><span>${labels[key] || key}</span><span>${value}</span></div>
        <div class="vocal-track">${marker}</div>
      </div>`;
  });
}

function openDetails(data) {
  document.getElementById("finalEmotion").textContent =
    data.final_emotion || "Unavailable";
  document.getElementById("finalConfidence").textContent =
    data.final_confidence === null
      ? "No reliable signal"
      : `${Math.round(data.final_confidence * 100)}% estimated model score`;
  const conflictLabel = data.conflict_type === "none"
    ? "Voice and text signals agree"
    : data.conflict_type === "voice_text_disagreement"
      ? `Voice/text disagreement (strength ${Math.round((data.conflict_strength || 0) * 100)}%)`
      : data.conflict_type
        ? `Signal status: ${data.conflict_type.replaceAll("_", " ")}`
        : "Signal agreement unavailable";
  document.getElementById("conflictSummary").textContent = conflictLabel;

  const voiceEntry = topEntry(data.audio_emotions);
  const textEntry = topEntry(data.text_emotions);
  document.getElementById("voiceTop").textContent =
    voiceEntry ? `${voiceEntry[0]} — ${Math.round(voiceEntry[1] * 100)}%` : "Unavailable";
  document.getElementById("textTop").textContent =
    textEntry ? `${textEntry[0]} — ${Math.round(textEntry[1] * 100)}%` : "Unavailable";
  document.getElementById("languageValue").textContent =
    languageName(data.text_language || data.language);

  document.getElementById("transcriptBox").textContent =
    data.transcript ? `"${data.transcript}"` : "No speech detected";

  renderVocalProfile(data.vocal_profile);
  const quality = data.audio_quality || {};
  const flags = quality.quality_flags || [];
  const qualityText = flags.length
    ? `Flags: ${flags.join(", ")} · Reliability: ${Math.round((quality.reliability || 0) * 100)}%`
    : `Reliable recording · ${quality.window_count || 0} analysis window(s)`;
  document.getElementById("audioQualityBox").textContent = qualityText;

  const bars = Object.entries(data.fused_emotions || {}).sort((a, b) => b[1] - a[1]);
  const container = document.getElementById("barsContainer");
  container.innerHTML = "";
  bars.forEach(([label, score]) => {
    const pct = Math.round(score * 100);
    container.innerHTML += `
      <div class="bar-row">
        <div class="bar-label"><span>${label}</span><span>${pct}%</span></div>
        <div class="bar-track"><div class="bar-fill" style="width:${pct}%; background:${emotionColor(label)}"></div></div>
      </div>`;
  });

  const diagnostic = data.fusion_diagnostic;
  const breakdownContainer = document.getElementById("fusionBreakdownContainer");
  breakdownContainer.innerHTML = "";

  if (!diagnostic) {
    breakdownContainer.innerHTML =
      '<div class="fusion-explanation">Fusion breakdown is unavailable for this saved result.</div>';
  } else {
    const pct = (value) =>
      value == null ? "Unavailable" : `${(value * 100).toFixed(2)}%`;
    const raw = diagnostic.raw_weights || {};
    const normalized = diagnostic.normalized_weights || {};
    const audioAvailable = diagnostic.available?.audio === true;
    const textAvailable = diagnostic.available?.text === true;

    breakdownContainer.innerHTML = `
      <div class="fusion-summary">
        <div>Audio weight<strong>${pct(normalized.audio)}${raw.audio != null ? ` (raw ${pct(raw.audio)})` : ""}</strong></div>
        <div>Text weight<strong>${pct(normalized.text)}${raw.text != null ? ` (raw ${pct(raw.text)})` : ""}</strong></div>
      </div>
      <div class="fusion-table-wrap">
        <table class="fusion-table">
          <thead>
            <tr>
              <th>Emotion</th>
              <th>Audio score</th>
              <th>Text score</th>
              <th>Audio contribution</th>
              <th>Text contribution</th>
              <th>Fused score</th>
            </tr>
          </thead>
          <tbody>
            ${["angry", "disgust", "fearful", "happy", "neutral", "sad"].map((emotion) => {
              const audioScore = audioAvailable ? diagnostic.audio_scores?.[emotion] : null;
              const textScore = textAvailable ? diagnostic.text_scores?.[emotion] : null;
              const audioContribution =
                audioAvailable ? diagnostic.audio_contributions?.[emotion] : null;
              const textContribution =
                textAvailable ? diagnostic.text_contributions?.[emotion] : null;
              return `
                <tr>
                  <td>${emotion}</td>
                  <td>${pct(audioScore)}</td>
                  <td>${pct(textScore)}</td>
                  <td>${pct(audioContribution)}</td>
                  <td>${pct(textContribution)}</td>
                  <td>${pct(diagnostic.fused_scores?.[emotion])}</td>
                </tr>`;
            }).join("")}
          </tbody>
        </table>
      </div>`;

    const highest = diagnostic.highest;
    const second = diagnostic.second_highest;
    if (highest) {
      const margin = diagnostic.margin;
      breakdownContainer.innerHTML += `
        <div class="fusion-rankings">
          <div>Highest fused emotion<strong>${escapeHtml(highest.emotion)} — ${pct(highest.score)}</strong></div>
          <div>Second-highest<strong>${second ? `${escapeHtml(second.emotion)} — ${pct(second.score)}` : "Unavailable"}</strong></div>
          <div>Score margin<strong>${pct(margin)}</strong></div>
        </div>
        <div class="fusion-explanation">
          <strong>${escapeHtml(highest.emotion)}</strong> received the highest fused score at
          ${pct(highest.score)}${second ? `, compared with ${escapeHtml(second.emotion)} at ${pct(second.score)} (difference ${pct(margin)}).` : "."}
        </div>`;
    } else {
      breakdownContainer.innerHTML +=
        '<div class="fusion-explanation">No fused emotion is available because neither modality produced a usable score.</div>';
    }
  }

  detailsModal.showModal();
  detailsModal.scrollTop = 0;
}

// Show the AI-replies privacy notice only when the backend has them switched on.
const STATUS_URL = API_URL.replace(/\/analyze$/, "/status");
fetch(STATUS_URL)
  .then((r) => r.json())
  .then((status) => {
    document.getElementById("llmNotice").hidden = !status.llm_replies;
  })
  .catch(() => {});

renderInbox();
