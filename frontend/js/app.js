/* ECHON frontend: conversations, voice and text messages, analysis display. */
(function () {
  "use strict";

  // ---------- Configuration ----------
  // Locally the API runs on 127.0.0.1:8000; another local backend can be chosen
  // with ?api=http://127.0.0.1:PORT (only localhost addresses). When the page is
  // hosted, js/config.js supplies the deployed API's address.
  const API_BASE = (() => {
    const LOCAL_HOSTS = ["127.0.0.1", "localhost"];
    const hosted = ((window.ECHON_CONFIG || {}).apiBase || "").replace(/\/+$/, "");
    if (hosted && !LOCAL_HOSTS.includes(location.hostname)) return hosted;
    const fallback = "http://127.0.0.1:8000";
    try {
      const requested = new URLSearchParams(location.search).get("api");
      if (!requested) return fallback;
      const url = new URL(requested);
      return LOCAL_HOSTS.includes(url.hostname) ? url.origin : fallback;
    } catch (_) {
      return fallback;
    }
  })();
  const API_URL = `${API_BASE}/analyze`;
  const CHAT_API_URL = `${API_BASE}/chat`;
  const STATUS_URL = `${API_BASE}/status`;
  const SPEAK_URL = `${API_BASE}/speak`;
  // Storage keys are unchanged so existing conversations keep working.
  const STORAGE_KEY = "echora-chats";
  const THEME_KEY = "echora-theme";
  const SPOKEN_LANGUAGE_KEY = "echora-spoken-language";
  const SOUND_KEY = "echora-sound";
  const FACE_CONSENT_KEY = "echora-face-consent";
  const HISTORY_TURNS = 16;
  const EMOTIONS = ["angry", "disgust", "fearful", "happy", "neutral", "sad"];

  const $ = (selector, rootNode = document) => rootNode.querySelector(selector);
  const $$ = (selector, rootNode = document) => [...rootNode.querySelectorAll(selector)];
  const root = document.documentElement;

  function storageGet(key) {
    try { return localStorage.getItem(key); } catch (_) { return null; }
  }
  function storageSet(key, value) {
    try { localStorage.setItem(key, value); } catch (_) { /* storage blocked or full */ }
  }

  function escapeHtml(text) {
    const div = document.createElement("div");
    div.textContent = text == null ? "" : String(text);
    return div.innerHTML;
  }

  // Message text with per-line direction and isolated English/Urdu runs
  // (js/bidi.js). The text itself is never changed or reordered.
  function messageHtml(text) {
    return window.EchonBidi ? window.EchonBidi.toHtml(text) : escapeHtml(text);
  }

  function titleCase(word) {
    return word ? word.charAt(0).toUpperCase() + word.slice(1) : "";
  }

  // ---------- Toast ----------
  const toastEl = $("#toast");
  let toastTimer;
  function toast(message) {
    toastEl.textContent = message;
    toastEl.hidden = false;
    requestAnimationFrame(() => toastEl.classList.add("show"));
    clearTimeout(toastTimer);
    toastTimer = setTimeout(() => {
      toastEl.classList.remove("show");
      setTimeout(() => { toastEl.hidden = true; }, 250);
    }, 3200);
  }

  // ---------- Theme ----------
  function applyTheme(theme) {
    root.setAttribute("data-theme", theme);
    storageSet(THEME_KEY, theme);
    $$(".theme-toggle").forEach((button) =>
      button.setAttribute("aria-label", theme === "dark" ? "Switch to light theme" : "Switch to dark theme"));
  }
  const prefersDark = window.matchMedia && matchMedia("(prefers-color-scheme: dark)").matches;
  applyTheme(storageGet(THEME_KEY) || (prefersDark ? "dark" : "light"));
  $$(".theme-toggle").forEach((button) => {
    button.addEventListener("click", () =>
      applyTheme(root.getAttribute("data-theme") === "dark" ? "light" : "dark"));
  });

  // ---------- Echo, ECHON's voice, and the mood of the page ----------
  const echos = Object.fromEntries(["home", "chat", "live"].map((name) =>
    [name, new window.EchoCharacter($(`#${name}Echo`))]));
  const eachEcho = (fn) => Object.values(echos).forEach(fn);
  const voice = new window.EchonVoice(SPEAK_URL);
  let soundOn = storageGet(SOUND_KEY) !== "off";

  function setMood(emotion, feeling) {
    const mood = EMOTIONS.includes(emotion) ? emotion : "neutral";
    root.dataset.mood = mood;
    eachEcho((echo) => echo.setMood(emotion === "caring" ? "caring" : mood, feeling));
  }
  /** The mood a reply calls for. In a crisis Echo is calm and never smiles. */
  function moodOf(analysis) {
    if (!analysis) return "neutral";
    return String(analysis.response_strategy).startsWith("crisis") ? "caring" : analysis.reply_emotion;
  }
  function setEchoState(state) { eachEcho((echo) => echo.setState(state)); wake(); }

  const LINES = {
    idle: ["I'm all ears.", "Go on, I'm listening.", "Take your time."],
    listening: ["Mm-hm…"], thinking: ["Let me think…", "Hmm, one second…"], speaking: [""],
    poke: ["Hey! That tickles.", "Boop received.", "Oi, I'm working here.", "Hehe. Again?", "Arey, bas karo!"],
  };
  const pick = (list) => list[Math.floor(Math.random() * list.length)];
  const presenceLine = $("#presenceLine");
  function say(kind) { if (LINES[kind]) presenceLine.textContent = pick(LINES[kind]); }

  $("#presencePoke").addEventListener("click", () => { echos.chat.poke(); say("poke"); });

  function renderSound() {
    $$("[data-sound-toggle]").forEach((button) => {
      button.setAttribute("aria-pressed", String(soundOn));
      button.setAttribute("aria-label", soundOn ? "Turn off ECHON's voice" : "Turn on ECHON's voice");
    });
  }
  $$("[data-sound-toggle]").forEach((button) => button.addEventListener("click", () => {
    soundOn = !soundOn;
    storageSet(SOUND_KEY, soundOn ? "on" : "off");
    if (!soundOn) voice.stop();
    renderSound();
    toast(soundOn ? "I'll read my replies aloud" : "I'll keep quiet");
  }));
  renderSound();
  document.addEventListener("pointerdown", () => voice.unlock());
  document.addEventListener("keydown", () => voice.unlock());

  /** Speak one of ECHON's replies; resolves when it ends or is interrupted. */
  async function speakReply(message) {
    const node = () => $(`[data-msg-id="${message.id}"]`);
    const finished = await voice.speak(message.text, {
      language: message.language, mood: message.mood,
      onStart: () => { setEchoState("speaking"); presenceLine.textContent = ""; node()?.classList.add("speaking"); },
      onLevel: (level) => eachEcho((echo) => echo.setLevel(level)),
    });
    node()?.classList.remove("speaking");
    if (echos.chat.state === "speaking") { setEchoState("idle"); say("idle"); }
    return finished;
  }

  // Left alone for a while, Echo dozes off; any movement wakes it.
  let sleepTimer;
  function wake() {
    clearTimeout(sleepTimer);
    if (echos.home.state === "sleeping") eachEcho((echo) => echo.setState("idle"));
    sleepTimer = setTimeout(() => { if (echos.home.state === "idle") eachEcho((echo) => echo.setState("sleeping")); }, 80000);
  }
  ["pointermove", "keydown", "pointerdown"].forEach((name) => document.addEventListener(name, wake, { passive: true }));
  wake();

  // Home greeting: changes now and then, one springy word at a time.
  const GREETINGS = ["How are you, really?", "Tell me about your day.", "Good news or bad news?", "Aur sunao, kya haal hai?", "Say it however it comes out."];
  let greeting = new Date().getDate() % GREETINGS.length;
  function showGreeting() {
    $("#heroTitle").innerHTML = GREETINGS[greeting].split(" ")
      .map((word, i) => `<span class="word" style="--i:${i}">${escapeHtml(word)}</span>`).join(" ");
  }
  showGreeting();
  setInterval(() => {
    if (document.hidden || !$("#landing").classList.contains("active") || echos.home.state !== "idle") return;
    greeting = (greeting + 1) % GREETINGS.length;
    showGreeting();
    const bubble = $("#echoSays");
    if (Math.random() < 0.5) {
      bubble.textContent = pick(["Psst. Tap me.", "I don't bite.", "Chai first?", "Boring day? Same."]);
      bubble.hidden = false;
      echos.home.nod();
      setTimeout(() => { bubble.hidden = true; }, 3600);
    }
  }, 9000);

  // ---------- Facial expression (opt-in; js/face.js) ----------
  const face = window.EchonFace;
  const faceView = $("#faceView");
  const faceMesh = $("#faceMesh");
  let liveFace = null;

  function placeFace(slot) {
    slot.appendChild(faceView);
    faceView.hidden = !face.active;
    if (face.active) $("#faceVideo").play().catch(() => {});
  }
  function restoreFace() { placeFace($("#liveModal").open ? $("#liveFaceSlot") : $("#faceSlot")); }
  function renderFaceToggle() {
    $$("[data-face-toggle]").forEach((button) => {
      button.setAttribute("aria-pressed", String(face.active));
      button.setAttribute("aria-label", face.active ? "Turn off face reading" : "Turn on face reading");
    });
  }
  function askFaceConsent() {
    if (storageGet(FACE_CONSENT_KEY) === "yes") return Promise.resolve(true);
    const modal = $("#faceConsent");
    return new Promise((resolve) => {
      let answer = false;
      $("#faceYes").onclick = () => { answer = true; storageSet(FACE_CONSENT_KEY, "yes"); modal.close(); };
      $("#faceNo").onclick = () => modal.close();
      modal.addEventListener("close", () => resolve(answer), { once: true });
      modal.showModal();
    });
  }
  async function ensureFace() {
    if (face.active) return true;
    if (!(await askFaceConsent())) return false;
    $("#faceReading").textContent = "Warming up…";
    faceView.hidden = false;
    try {
      const started = await face.start($("#faceVideo"));
      faceView.hidden = !started;
      renderFaceToggle();
      return started;
    } catch (error) {
      faceView.hidden = true;
      toast(error.message);
      return false;
    }
  }
  $$("[data-face-toggle]").forEach((button) => button.addEventListener("click", async () => {
    if (face.active) { face.stop(); return; }
    restoreFace();
    if (await ensureFace()) toast(face.source === "infrared" ? "I can see your expression now, through the infrared camera" : "I can see your expression now");
  }));
  face.subscribe((state) => {
    if (state.stopped) { faceView.hidden = true; liveFace = null; renderFaceToggle(); renderSignals(); return; }
    const ctx = faceMesh.getContext("2d");
    faceMesh.width = 320; faceMesh.height = 240;
    if (!state.face) {
      liveFace = null;
      $("#faceReading").textContent = "I can't see your face";
      renderSignals();
      return;
    }
    const top = topEntry(state.scores);
    liveFace = { emotion: top[0], value: top[1] };
    ctx.fillStyle = getComputedStyle(root).getPropertyValue("--mood");
    state.landmarks.forEach((point, i) => {
      if (i % 3) return;
      ctx.beginPath(); ctx.arc(point.x * 320, point.y * 240, 1.15, 0, 7); ctx.fill();
    });
    const moves = state.movements.join(", ");
    const looks = state.surprise >= 0.6 && ["neutral", "happy", "fearful"].includes(top[0]) ? "surprised" : top[0];
    $("#faceReading").textContent = `Looks ${looks}${moves ? `: ${moves}` : ""}`;
    renderSignals();
  });

  // ---------- Presence panel ----------
  let lastAnalysis = null;
  function renderSignals() {
    const list = $("#signals");
    const data = lastAnalysis || {};
    const words = topEntry(data.text_emotions);
    const heard = topEntry(data.audio_emotions);
    const seen = liveFace ? [liveFace.emotion, liveFace.value] : data.face ? [data.face.top_emotion, data.face.confidence] : null;
    const rows = [["Words", words, "waiting"], ["Voice", heard, lastAnalysis ? "typed" : "waiting"], ["Face", seen, face.active ? "looking" : "off"]];
    if (!list.children.length) {
      list.innerHTML = rows.map(([name]) => `<li class="signal"><b>${name}</b><div class="bar-track"><div class="bar-fill"></div></div><span></span></li>`).join("");
    }
    rows.forEach(([, entry, empty], i) => {
      const row = list.children[i];
      row.className = `signal${entry ? ` emo-${entry[0]}` : " off"}`;
      $(".bar-fill", row).style.width = entry ? `${Math.round(entry[1] * 100)}%` : "0";
      row.lastElementChild.textContent = entry ? entry[0] : empty;
    });
  }

  function renderJourney(chat) {
    const moods = chat.messages.filter((m) => m.role === "user" && m.status === "done" && m.analysis).slice(-14)
      .map((m) => [m.analysis.reply_emotion || m.analysis.final_emotion || "neutral", m.analysis.final_confidence || 0.4]);
    $("#journey").hidden = moods.length < 2;
    const track = $("#journeyTrack");
    // Only new bars animate in.
    while (track.children.length > moods.length) track.firstElementChild.remove();
    moods.forEach(([emotion, score], i) => {
      const bar = track.children[i] || track.appendChild(document.createElement("i"));
      bar.className = `emo-${emotion}`;
      bar.style.setProperty("--h", `${Math.round(30 + Math.min(1, score * 1.3) * 70)}%`);
      bar.title = titleCase(emotion);
    });
  }

  /** Echo's reaction to an analysed message. A crisis is never playful. */
  function react(data) {
    lastAnalysis = data;
    const crisis = String(data.response_strategy).startsWith("crisis");
    // A finer feeling gives Echo a finer face, when the reply built on it.
    setMood(moodOf(data), data.feeling && data.reply_emotion === data.final_emotion ? data.feeling.name : null);
    renderSignals();
    if (crisis) return;
    const intent = data.conversation && data.conversation.intent;
    if (intent === "good_news") { window.EchonPlay.party(); eachEcho((echo) => echo.hop()); }
    else if (data.reply_emotion === "happy") eachEcho((echo) => echo.hop());
    else eachEcho((echo) => echo.nod());
  }

  // ---------- Screens ----------
  function showScreen(id) {
    $$(".screen").forEach((screen) => screen.classList.toggle("active", screen.id === id));
    document.body.classList.toggle("in-chat", id === "chat");
    if (id === "landing") { closeDrawer(); setMood("neutral"); voice.stop(); }
  }

  // ---------- Chat storage ----------
  // Chats live only in this browser. Audio is never stored; a recording can be
  // replayed or re-sent only during the session that captured it.
  let chats = loadChats();
  let currentChatId = null;
  const audioStore = new Map(); // message id -> {url, blob, extension}

  function loadChats() {
    try {
      const saved = JSON.parse(storageGet(STORAGE_KEY)) || [];
      saved.forEach((chat) =>
        chat.messages.forEach((msg) => {
          if (msg.status === "pending") {
            msg.status = "error";
            msg.error = "Analysis was interrupted.";
          }
        }));
      return saved;
    } catch (_) {
      return [];
    }
  }

  function saveChats() {
    storageSet(STORAGE_KEY, JSON.stringify(chats));
  }

  function newId() {
    return Date.now().toString(36) + Math.random().toString(36).slice(2, 7);
  }

  const getChat = (id) => chats.find((chat) => chat.id === id);

  function createChat() {
    const chat = { id: newId(), title: null, createdAt: Date.now(), updatedAt: Date.now(), messages: [] };
    chats.unshift(chat);
    saveChats();
    return chat;
  }

  function chatTitle(chat) {
    if (chat.title) return chat.title;
    const first = chat.messages.find((m) => m.role === "user" && m.text);
    if (first) return first.text.length > 60 ? `${first.text.slice(0, 60).trim()}…` : first.text;
    return "New conversation";
  }

  function relativeTime(ts) {
    const diff = (Date.now() - ts) / 1000;
    if (diff < 60) return "Just now";
    if (diff < 3600) return `${Math.floor(diff / 60)} min ago`;
    if (diff < 86400) return `${Math.floor(diff / 3600)} h ago`;
    const date = new Date(ts);
    const sameYear = date.getFullYear() === new Date().getFullYear();
    return date.toLocaleDateString(undefined, { month: "short", day: "numeric", ...(sameYear ? {} : { year: "numeric" }) });
  }

  const hasPending = (chat) => Boolean(chat && chat.messages.some((m) => m.status === "pending"));

  // ---------- Spoken language ----------
  // "auto" lets the server detect English or Urdu and never forces Urdu.
  // "mixed" (Urdu + English) keeps English words in English letters; "ur" is
  // Urdu only. "en" on Urdu speech translates it.
  const SPOKEN_LANGUAGES = ["auto", "en", "ur", "mixed"];
  const SPOKEN_LANGUAGE_NAMES = { auto: "Detect", en: "English", ur: "Urdu", mixed: "Urdu + English" };
  // "ur" used to mean "Urdu / mixed"; it now means Urdu only, so a saved "ur"
  // from before the split keeps its old behaviour as "mixed".
  if (storageGet(SPOKEN_LANGUAGE_KEY) === "ur" && storageGet(SPOKEN_LANGUAGE_KEY + "-v2") !== "1") {
    storageSet(SPOKEN_LANGUAGE_KEY, "mixed");
  }
  storageSet(SPOKEN_LANGUAGE_KEY + "-v2", "1");
  let spokenLanguage = SPOKEN_LANGUAGES.includes(storageGet(SPOKEN_LANGUAGE_KEY))
    ? storageGet(SPOKEN_LANGUAGE_KEY) : "auto";

  function setSpokenLanguage(value) {
    spokenLanguage = value;
    storageSet(SPOKEN_LANGUAGE_KEY, value);
    $$("[data-lang]").forEach((button) => {
      const on = button.dataset.lang === value;
      button.classList.toggle("on", on);
      button.setAttribute("aria-checked", String(on));
      button.tabIndex = on ? 0 : -1;
    });
    $$("[data-lang-select]").forEach((select) => { select.value = value; });
    placeLanguageThumbs();
  }

  // The sliding highlight behind the chosen language (vertical rail or row).
  function placeLanguageThumbs() {
    $$("[data-lang-group]").forEach((group) => {
      const thumb = $(".seg-thumb", group);
      const active = $("[data-lang].on", group);
      if (!thumb || !active || !active.offsetWidth) return;
      group.style.setProperty("--tx", `${active.offsetLeft}px`);
      group.style.setProperty("--ty", `${active.offsetTop}px`);
      group.style.setProperty("--tw", `${active.offsetWidth}px`);
      group.style.setProperty("--th", `${active.offsetHeight}px`);
      // Appear in place first; animate only later changes.
      if (!group.dataset.ready) requestAnimationFrame(() => { group.dataset.ready = "1"; });
    });
  }
  if ("ResizeObserver" in window) {
    const watcher = new ResizeObserver(() => placeLanguageThumbs());
    $$("[data-lang-group]").forEach((group) => watcher.observe(group));
  }
  if (document.fonts && document.fonts.ready) document.fonts.ready.then(placeLanguageThumbs);
  $$("[data-lang]").forEach((button) => button.addEventListener("click", () => setSpokenLanguage(button.dataset.lang)));
  $$("[data-lang-group]").forEach((group) => group.addEventListener("keydown", (event) => {
    if (!["ArrowLeft", "ArrowRight", "ArrowUp", "ArrowDown"].includes(event.key)) return;
    const buttons = $$("[data-lang]", group);
    const index = buttons.findIndex((b) => b.dataset.lang === spokenLanguage);
    const forward = event.key === "ArrowRight" || event.key === "ArrowDown";
    const next = buttons[(index + (forward ? 1 : buttons.length - 1)) % buttons.length];
    setSpokenLanguage(next.dataset.lang);
    next.focus();
    event.preventDefault();
  }));
  $$("[data-lang-select]").forEach((select) => select.addEventListener("change", () => setSpokenLanguage(select.value)));
  setSpokenLanguage(spokenLanguage);

  // ---------- Recording (one shared recorder for both microphones) ----------
  const { VoiceRecorder, MAX_SECONDS } = window.EchonRecorder;
  const recorder = new VoiceRecorder();

  function makeView(container, source, idleText) {
    const bars = $$(".level-bars i", container);
    const statusEls = [
      ...$$("[data-recorder-status]", container),
      ...(container.id === "composerRecorder" ? [$(".composer-note")] : []),
    ];
    const inlineStatus = $("[data-recorder-status-inline]", container);
    const timer = $("[data-recorder-timer]", container);
    const view = {
      source,
      container,
      button: $("[data-recorder-btn]", container),
      idleText,
      setStatus(text, tone = "") {
        statusEls.forEach((el) => {
          el.textContent = text;
          el.dataset.tone = tone;
        });
      },
      onTick(elapsed, max) {
        const seconds = Math.floor(elapsed);
        const label = `${Math.floor(seconds / 60)}:${String(seconds % 60).padStart(2, "0")}`;
        if (timer) timer.textContent = label;
        if (source === "home") view.setStatus(`Listening… ${label}  ·  tap to stop`);
        if (max - elapsed <= 10 && max - elapsed > 0 && inlineStatus) inlineStatus.textContent = "Almost at the limit";
      },
      onLevel(level) {
        eachEcho((echo) => { if (echo.state === "listening") echo.setLevel(level); });
        container.style.setProperty("--level", level.toFixed(3));
        bars.forEach((bar, i) => {
          const shape = 0.45 + 0.55 * Math.sin(((i + 1) / (bars.length + 1)) * Math.PI);
          const jitter = 0.75 + Math.random() * 0.5;
          bar.style.setProperty("--h", Math.max(0.12, Math.min(1, level * shape * jitter * 1.6)).toFixed(3));
        });
      },
    };
    return view;
  }

  const homeView = makeView($("#homeRecorder"), "home", "Tap Echo and talk");
  const composerView = makeView($("#composerRecorder"), "conversation", "");

  recorder.onChange((state, view) => {
    [homeView, composerView].forEach((v) => {
      const active = v === view;
      v.container.dataset.state = active ? state : (state === "requesting" || state === "recording" ? "locked" : "idle");
      const recording = active && state === "recording";
      v.button.setAttribute("aria-label",
        recording ? "Stop recording and send" : v.source === "home" ? "Start recording" : "Record a voice message");
      v.button.setAttribute("aria-pressed", String(recording));
    });
    setEchoState(state === "recording" ? "listening" : state === "processing" ? "thinking" : "idle");
    if (state !== "recording") eachEcho((echo) => echo.setLevel(0));
    say(state === "recording" ? "listening" : state === "processing" ? "thinking" : "idle");
    if (state === "recording") face.beginWindow();
    if (!view) return;
    if (state === "requesting") view.setStatus("Waiting for microphone permission…");
    if (state === "recording") {
      view.setStatus(view.source === "home" ? "Listening… 0:00  ·  tap to stop" : "Listening — tap stop to send, or discard");
      const inline = $("[data-recorder-status-inline]", view.container);
      if (inline) inline.textContent = "Listening";
    }
    if (state === "idle") view.setStatus(view.idleText);
    updateComposer();
  });

  async function toggleRecording(view) {
    if (recorder.state === "recording" && recorder.view === view) {
      recorder.stop();
      return;
    }
    if (recorder.busy) return;
    voice.stop();
    if (view === composerView && hasPending(getChat(currentChatId))) return;

    let result;
    try {
      result = await recorder.start(view);
    } catch (error) {
      if (error.code === "cancelled") {
        recorder.done();
        view.setStatus(view.idleText);
        return;
      }
      recorder.fail(view);
      view.setStatus(error.message, "error");
      return;
    }
    recorder.done();
    view.setStatus(view.idleText);

    if (view === homeView) {
      const chat = createChat();
      openChat(chat.id);
      sendVoiceMessage(chat.id, result, { source: "home" });
    } else {
      sendVoiceMessage(currentChatId, result, { source: "conversation" });
    }
  }

  [homeView, composerView].forEach((view) => view.button.addEventListener("click", () => toggleRecording(view)));
  $("[data-recorder-cancel]").addEventListener("click", () => recorder.cancel());
  document.addEventListener("keydown", (event) => {
    if (event.key === "Escape" && recorder.state === "recording") recorder.cancel();
  });

  // ---------- Sending a voice message ----------
  const VOICE_STEPS = ["Uploading your recording", "Transcribing speech", "Reading the words and the voice", "Writing a reply"];
  const TEXT_STEPS = ["Reading your message", "Considering the conversation", "Writing a reply"];

  function blobRecord(result) {
    return { url: URL.createObjectURL(result.blob), blob: result.blob, extension: result.extension || "webm" };
  }

  async function sendVoiceMessage(chatId, result, options = {}) {
    const chat = getChat(chatId);
    if (!chat) return null;
    const { existingMsg = null, languageOverride = null, source = "conversation" } = options;
    const expression = existingMsg ? null : face.summarize();

    const msg = existingMsg || { id: newId(), role: "user", text: "", kind: "voice", createdAt: Date.now() };
    msg.status = "pending";
    msg.kind = "voice";
    delete msg.error;
    if (!existingMsg) {
      chat.messages.push(msg);
      audioStore.set(msg.id, blobRecord(result));
    }
    const audio = audioStore.get(msg.id);
    chat.updatedAt = Date.now();
    saveChats();
    renderInbox();
    renderThread();
    recorder.processing(composerView);
    composerView.setStatus("Analyzing your recording…");

    const language = languageOverride || spokenLanguage;
    const formData = new FormData();
    formData.append("file", audio.blob, `recording.${audio.extension}`);
    formData.append("history", JSON.stringify(conversationHistory(chat, msg)));
    formData.append("spoken_language", language);
    formData.append("client_source", source);
    if (expression) formData.append("face", JSON.stringify(expression));

    const diagnostic = { source, endpoint: API_URL, bytes: audio.blob.size, type: audio.blob.type, language };
    try {
      const response = await fetch(API_URL, { method: "POST", body: formData });
      diagnostic.status = response.status;
      const data = await parseApiResponse(response);
      if (!response.ok) throw new ApiRequestError(data);
      diagnostic.speechStatus = data.speech_status;
      msg.status = "done";
      msg.text = data.transcript || "";
      msg.analysis = data;
      msg.speechStatus = data.speech_status || (data.transcript ? "ok" : legacySpeechStatus(data));
      removeReplyFor(chat, msg);
      if (msg.speechStatus === "ok") insertReply(chat, msg, data);
    } catch (error) {
      diagnostic.error = error.code || "network_error";
      msg.status = "error";
      msg.error = requestErrorMessage(error);
    }
    console.debug("[echon-audio] upload finished", diagnostic);
    recorder.done();
    composerView.setStatus("");
    chat.updatedAt = Date.now();
    saveChats();
    renderInbox();
    if (chatId === currentChatId) renderThread();
    return msg;
  }

  function legacySpeechStatus(data) {
    if (data.language === "uncertain") return "language_not_confirmed";
    if (data.language === "unsupported") return "unsupported_language";
    return "no_speech";
  }

  // Replies sit directly after the message they answer, also after a retry.
  function insertReply(chat, msg, data) {
    const index = chat.messages.indexOf(msg);
    const reply = {
      id: newId(), role: "bot", replyTo: msg.id, text: data.response || "I'm here and listening.", createdAt: Date.now(),
      language: (data.text_analysis && data.text_analysis.response_language) || "english",
      mood: data.reply_emotion || "neutral", strategy: data.response_strategy,
    };
    chat.messages.splice(index + 1, 0, reply);
    revealId = reply.id;
    if (chat.id === currentChatId) {
      react(data);
      // In a hands-free conversation the loop below speaks, so it can listen again after.
      if (soundOn && !live.on) setTimeout(() => speakReply(reply), 60);
    }
    refreshModelStatus();
    return reply;
  }

  function removeReplyFor(chat, msg) {
    const index = chat.messages.indexOf(msg);
    const next = chat.messages[index + 1];
    if (next && next.role === "bot" && next.replyTo === msg.id) chat.messages.splice(index + 1, 1);
  }

  // Earlier turns before `upTo`, oldest first: each analysed message's text,
  // emotion, the reply strategy ECHON used, and ECHON's reply.
  function conversationHistory(chat, upTo) {
    const turns = [];
    const end = chat.messages.indexOf(upTo);
    chat.messages.slice(0, end < 0 ? undefined : end).forEach((m, i, list) => {
      if (m.role !== "user" || m.status !== "done" || !m.text) return;
      const reply = list[i + 1] && list[i + 1].role === "bot" ? list[i + 1].text : "";
      turns.push({
        // The emotion ECHON's reply acted on (a reading the words did not back is not carried forward).
        emotion: (m.analysis && (m.analysis.reply_emotion || m.analysis.final_emotion || m.analysis.text_top_emotion)) || null,
        response: reply,
        text: m.text,
        strategy: (m.analysis && m.analysis.response_strategy) || null,
      });
    });
    return turns.slice(-HISTORY_TURNS);
  }

  function retryMessage(msgId, languageOverride = null) {
    const chat = getChat(currentChatId);
    const msg = chat && chat.messages.find((m) => m.id === msgId);
    if (!msg || hasPending(chat)) return;
    const audio = audioStore.get(msgId);
    if (audio) {
      sendVoiceMessage(chat.id, null, { existingMsg: msg, languageOverride, source: "conversation" });
    } else if (msg.text) {
      sendTextMessage(chat.id, msg.text, msg);
    }
  }

  // ---------- API errors ----------
  class ApiRequestError extends Error {
    constructor(payload) {
      super((payload && payload.error && payload.error.message) || "The server rejected the request.");
      this.code = (payload && payload.error && payload.error.code) || "request_failed";
      this.requestId = payload && payload.error && payload.error.request_id;
    }
  }
  class MalformedResponseError extends Error {
    constructor(status) {
      super(`The server returned an invalid response (${status}).`);
      this.code = "malformed_response";
    }
  }
  async function parseApiResponse(response) {
    try { return await response.json(); } catch (_) { throw new MalformedResponseError(response.status); }
  }
  function requestErrorMessage(error) {
    const code = error instanceof ApiRequestError || error instanceof MalformedResponseError ? error.code : "network_error";
    const messages = {
      missing_file: "No recording was captured.",
      upload_too_large: "The recording is too large. Keep it under 10 MB.",
      recording_too_long: "The recording is too long. Keep it under 60 seconds.",
      unsupported_media_type: "This recording format is not supported by the server.",
      empty_upload: "The recording was empty.",
      invalid_history: "The conversation history couldn't be read. Try starting a new conversation.",
      empty_message: "Type a message before sending it.",
      chat_failed: "The message could not be analysed.",
      message_too_long: "That message is very long. Try splitting it up.",
      invalid_face: "The expression reading couldn't be used. Try again with the camera off.",
      invalid_audio: "The audio could not be decoded.",
      conversion_timeout: "Audio processing took too long. Try a shorter recording.",
      analysis_failed: "The audio could not be analysed.",
      malformed_response: "The server returned an invalid response.",
      network_error: "The ECHON server could not be reached. Check that the backend is running, then try again.",
    };
    const requestId = error.requestId ? ` (request ${error.requestId.slice(0, 8)})` : "";
    return `${messages[code] || error.message || "Something went wrong."}${requestId}`;
  }

  // ---------- Text messages ----------
  const chatInput = $("#chatInput");
  const sendButton = $("#sendMessageBtn");

  function autoGrow() {
    chatInput.style.height = "auto";
    chatInput.style.height = `${Math.min(chatInput.scrollHeight, 168)}px`;
  }
  chatInput.addEventListener("input", () => { autoGrow(); updateComposer(); });
  chatInput.addEventListener("keydown", (event) => {
    if (event.key === "Enter" && !event.shiftKey && !event.isComposing && event.keyCode !== 229) {
      event.preventDefault();
      sendTextMessage(currentChatId, chatInput.value);
    }
  });
  sendButton.addEventListener("click", () => sendTextMessage(currentChatId, chatInput.value));

  function updateComposer() {
    const busy = hasPending(getChat(currentChatId));
    const recordingHere = recorder.view === composerView && recorder.busy;
    chatInput.disabled = busy || recordingHere;
    sendButton.disabled = busy || recordingHere || !chatInput.value.trim();
    composerView.button.disabled = (busy && !recordingHere) || (recorder.busy && recorder.view !== composerView);
    $("#composerRecorder").classList.toggle("has-text", Boolean(chatInput.value.trim()));
  }

  async function sendTextMessage(chatId, text, existingMsg = null) {
    const message = (existingMsg ? existingMsg.text : text || "").trim();
    if (!message) return;
    let chat = getChat(chatId);
    if (!chat) {
      chat = createChat();
      chatId = chat.id;
      openChat(chatId);
    }
    if (hasPending(chat)) return;

    const msg = existingMsg || { id: newId(), role: "user", text: message, kind: "text", createdAt: Date.now() };
    msg.status = "pending";
    delete msg.error;
    if (!existingMsg) {
      chat.messages.push(msg);
      chatInput.value = "";
      autoGrow();
    }
    chat.updatedAt = Date.now();
    voice.stop();
    const expression = face.summarize();
    setEchoState("thinking");
    say("thinking");
    saveChats();
    renderInbox();
    if (chatId === currentChatId) renderThread();

    try {
      const response = await fetch(CHAT_API_URL, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ message: msg.text, history: conversationHistory(chat, msg), ...(expression ? { face: expression } : {}) }),
      });
      const data = await parseApiResponse(response);
      if (!response.ok) throw new ApiRequestError(data);
      msg.status = "done";
      msg.analysis = data;
      removeReplyFor(chat, msg);
      setEchoState("idle");
      say("idle");
      insertReply(chat, msg, data);
    } catch (error) {
      setEchoState("idle");
      say("idle");
      msg.status = "error";
      msg.error = requestErrorMessage(error);
    }
    chat.updatedAt = Date.now();
    saveChats();
    renderInbox();
    if (chatId === currentChatId) renderThread();
    if (chatId === currentChatId && !chatInput.disabled) chatInput.focus();
  }

  // ---------- Sidebar ----------
  const inboxList = $("#inboxList");
  const inbox = $("#inbox");
  const scrim = $("#scrim");
  const inboxToggle = $("#inboxToggle");

  function openDrawer() {
    inbox.classList.add("open");
    scrim.hidden = false;
    requestAnimationFrame(() => scrim.classList.add("show"));
    inboxToggle.setAttribute("aria-expanded", "true");
    const active = $(".inbox-item.active .inbox-open", inbox) || $(".inbox-open", inbox);
    active && active.focus();
  }
  function closeDrawer() {
    inbox.classList.remove("open");
    scrim.classList.remove("show");
    scrim.hidden = true;
    inboxToggle.setAttribute("aria-expanded", "false");
  }
  inboxToggle.addEventListener("click", () => (inbox.classList.contains("open") ? closeDrawer() : openDrawer()));
  scrim.addEventListener("click", closeDrawer);
  document.addEventListener("keydown", (event) => {
    if (event.key === "Escape" && inbox.classList.contains("open")) closeDrawer();
  });

  function renderInbox() {
    const openInbox = $("#openInboxBtn");
    openInbox.hidden = chats.length === 0;
    $("#openInboxLabel").textContent = `Conversations (${chats.length})`;

    inboxList.innerHTML = "";
    if (!chats.length) {
      inboxList.innerHTML = `<li class="inbox-empty">No conversations yet.</li>`;
      return;
    }
    [...chats].sort((a, b) => b.updatedAt - a.updatedAt).forEach((chat) => {
      const li = document.createElement("li");
      li.className = "inbox-item" + (chat.id === currentChatId ? " active" : "");
      const pending = hasPending(chat);
      li.innerHTML = `
        <button class="inbox-open" type="button" ${chat.id === currentChatId ? 'aria-current="true"' : ""}>
          <span class="inbox-item-title" dir="auto">${escapeHtml(chatTitle(chat))}</span>
          <span class="inbox-item-meta">${pending ? '<span class="dot-pulse" aria-hidden="true"></span>Analysing' : escapeHtml(relativeTime(chat.updatedAt))}</span>
        </button>
        <button class="inbox-delete icon-btn" type="button" aria-label="Delete conversation" title="Delete"
                aria-expanded="false" ${pending ? "disabled" : ""}>
          <svg aria-hidden="true"><use href="#i-trash"/></svg>
        </button>
        <div class="inbox-confirm" role="group" aria-label="Confirm delete">
          <div class="inbox-confirm-inner">
            <p>Delete this conversation for good?</p>
            <div class="inbox-confirm-actions">
              <button class="confirm-cancel" type="button" tabindex="-1">Keep it</button>
              <button class="confirm-delete" type="button" tabindex="-1"><svg aria-hidden="true"><use href="#i-trash"/></svg>Delete</button>
            </div>
          </div>
        </div>`;
      li.style.setProperty("--i", inboxList.children.length);
      $(".inbox-open", li).addEventListener("click", () => openChat(chat.id));
      $(".inbox-delete", li).addEventListener("click", (event) => {
        event.stopPropagation();
        toggleDeleteConfirm(li, !li.classList.contains("confirming"));
      });
      $(".confirm-cancel", li).addEventListener("click", () => toggleDeleteConfirm(li, false));
      $(".confirm-delete", li).addEventListener("click", () => removeChatAnimated(li, chat.id));
      inboxList.appendChild(li);
    });
  }

  // One confirmation open at a time; it closes on Escape or a click elsewhere.
  function toggleDeleteConfirm(li, open) {
    $$(".inbox-item.confirming", inboxList).forEach((other) => {
      if (other !== li) toggleDeleteConfirm(other, false);
    });
    li.classList.toggle("confirming", open);
    $(".inbox-delete", li).setAttribute("aria-expanded", String(open));
    $$(".inbox-confirm button", li).forEach((button) => { button.tabIndex = open ? 0 : -1; });
    if (open) $(".confirm-cancel", li).focus({ preventScroll: true });
  }
  document.addEventListener("click", (event) => {
    if (!event.target.closest(".inbox-item.confirming")) {
      $$(".inbox-item.confirming", inboxList).forEach((li) => toggleDeleteConfirm(li, false));
    }
  });
  document.addEventListener("keydown", (event) => {
    const open = event.key === "Escape" && $(".inbox-item.confirming", inboxList);
    if (!open) return;
    toggleDeleteConfirm(open, false);
    $(".inbox-delete", open).focus();
  });

  function removeChatAnimated(li, id) {
    li.classList.add("leaving");
    let done = false;
    const finish = () => { if (!done) { done = true; deleteChat(id); } };
    li.addEventListener("animationend", finish, { once: true });
    setTimeout(finish, 600);  // in case the animation never runs
  }

  function openChat(id) {
    currentChatId = id;
    showScreen("chat");
    closeDrawer();
    voice.stop();
    const last = [...getChat(id).messages].reverse().find((m) => m.role === "user" && m.status === "done" && m.analysis);
    lastAnalysis = last ? last.analysis : null;
    setMood(moodOf(last && last.analysis));
    renderSignals();
    restoreFace();
    renderInbox();
    renderThread(true);
  }

  function deleteChat(id) {
    const chat = getChat(id);
    if (!chat || hasPending(chat)) return;
    chat.messages.forEach((m) => {
      const audio = audioStore.get(m.id);
      if (audio) URL.revokeObjectURL(audio.url);
      audioStore.delete(m.id);
    });
    chats = chats.filter((c) => c.id !== id);
    saveChats();
    if (currentChatId === id) {
      currentChatId = null;
      if (chats.length) openChat([...chats].sort((a, b) => b.updatedAt - a.updatedAt)[0].id);
      else showScreen("landing");
    }
    renderInbox();
    toast("Conversation deleted");
  }

  function goHome() {
    if (recorder.busy) return;
    face.stop();
    currentChatId = null;
    showScreen("landing");
    renderInbox();
  }
  $("#newChatBtn").addEventListener("click", goHome);
  $("#sidebarHome").addEventListener("click", goHome);
  $("#brandHome").addEventListener("click", (event) => { event.preventDefault(); goHome(); });

  $("#startTextChatBtn").addEventListener("click", () => {
    const chat = createChat();
    openChat(chat.id);
    chatInput.focus();
  });
  $("#openInboxBtn").addEventListener("click", () => {
    const latest = [...chats].sort((a, b) => b.updatedAt - a.updatedAt)[0];
    if (latest) openChat(latest.id);
  });

  // ---------- Thread ----------
  const thread = $("#thread");
  const threadTitle = $("#threadTitle");
  const renderedIds = new Set();
  const expanded = new Set();
  let pendingStepInterval;
  let revealId = null; // the reply whose words appear one by one
  const STARTERS = ["Tell me a joke", "I had a rough day", "Something good happened!", "Yaar bore ho raha hoon", "Help me decide something"];

  function renderThread(jump = false) {
    const chat = getChat(currentChatId);
    if (!chat) return;
    threadTitle.textContent = chatTitle(chat);

    const nearBottom = thread.scrollHeight - thread.scrollTop - thread.clientHeight < 120;
    thread.innerHTML = "";
    if (!chat.messages.length) {
      thread.innerHTML = `
        <div class="thread-empty">
          <p class="display">Start wherever you like</p>
          <p class="muted">Type or talk, in English, Urdu, or a mix of both.</p>
          <div class="starters">${STARTERS.map((text) => `<button type="button">${text}</button>`).join("")}</div>
        </div>`;
      $$(".starters button", thread).forEach((button) =>
        button.addEventListener("click", () => sendTextMessage(currentChatId, button.textContent)));
    }
    renderJourney(chat);
    const column = document.createElement("div");
    column.className = "thread-column";
    chat.messages.forEach((msg) => {
      const node = renderMessage(msg);
      if (!renderedIds.has(msg.id) && !jump) node.classList.add("enter");
      renderedIds.add(msg.id);
      column.appendChild(node);
    });
    thread.appendChild(column);
    if (jump || nearBottom || hasPending(chat)) thread.scrollTop = thread.scrollHeight;

    updateComposer();
    clearInterval(pendingStepInterval);
    const pending = chat.messages.find((m) => m.status === "pending");
    if (pending) {
      const steps = pending.kind === "text" ? TEXT_STEPS : VOICE_STEPS;
      let step = 0;
      pendingStepInterval = setInterval(() => {
        const label = $(".pending-step", thread);
        if (!label) return clearInterval(pendingStepInterval);
        step = Math.min(step + 1, steps.length - 1);
        label.textContent = steps[step];
      }, 1800);
    }
  }

  function renderMessage(msg) {
    const row = document.createElement("div");
    row.className = `msg msg-${msg.role}`;
    row.dataset.msgId = msg.id;

    if (msg.role === "bot") {
      const calm = !String(msg.strategy).startsWith("crisis") && ["fearful", "angry"].includes(msg.mood);
      row.innerHTML = `
        <div class="bubble bubble-bot" dir="auto">${messageHtml(msg.text)}</div>
        ${msg.strategy === "crisis" ? SUPPORT_CARD : msg.strategy === "crisis_comfort" ? SUPPORT_LINE : ""}
        <div class="bot-tools">
          <button class="icon-btn" type="button" data-speak aria-label="Hear this reply" title="Hear this reply"><svg aria-hidden="true"><use href="#i-sound"/></svg></button>
          ${calm ? '<button class="text-btn" type="button" data-open-breathe><svg aria-hidden="true"><use href="#i-wind"/></svg>Breathe with me</button>' : ""}
        </div>`;
      $("[data-speak]", row).addEventListener("click", () => {
        if (row.classList.contains("speaking")) voice.stop(); else speakReply(msg);
      });
      if (msg.id === revealId) { revealId = null; revealWords($(".bubble", row)); }
      return row;
    }

    const audio = audioStore.get(msg.id);
    const play = audio
      ? `<button class="play-btn" type="button" aria-label="Play your recording"><svg class="ico-play" aria-hidden="true"><use href="#i-play"/></svg><svg class="ico-pause" aria-hidden="true"><use href="#i-pause"/></svg></button>`
      : "";

    if (msg.status === "pending") {
      const steps = msg.kind === "text" ? TEXT_STEPS : VOICE_STEPS;
      row.innerHTML = `
        <div class="bubble bubble-user bubble-pending">
          ${msg.text ? `<div class="bubble-text" dir="auto">${messageHtml(msg.text)}</div>` : `<div class="bubble-text voice-label">${play}Voice message</div>`}
        </div>
        <div class="msg-meta"><span class="typing" aria-hidden="true"><i></i><i></i><i></i></span><span class="pending-step">${steps[0]}</span></div>`;
      bindPlay(row, audio);
      return row;
    }

    if (msg.status === "error") {
      const canRetry = Boolean(audio) || Boolean(msg.text);
      row.innerHTML = `
        <div class="bubble bubble-user bubble-muted">
          ${msg.text ? `<div class="bubble-text" dir="auto">${messageHtml(msg.text)}</div>` : `<div class="bubble-text voice-label">${play}Voice message</div>`}
        </div>
        <div class="notice notice-error" role="alert">
          <svg aria-hidden="true"><use href="#i-alert"/></svg>
          <div><p>${escapeHtml(msg.error || "Something went wrong.")}</p>
          ${canRetry ? `<div class="notice-actions"><button class="text-btn" type="button" data-retry><svg aria-hidden="true"><use href="#i-retry"/></svg>Try again</button></div>` : ""}</div>
        </div>`;
      const retry = $("[data-retry]", row);
      retry && retry.addEventListener("click", () => retryMessage(msg.id));
      bindPlay(row, audio);
      return row;
    }

    const status = msg.kind === "voice" || msg.analysis?.transcript !== undefined
      ? (msg.speechStatus || (msg.text ? "ok" : legacySpeechStatus(msg.analysis || {})))
      : "ok";
    if (status !== "ok") {
      row.innerHTML = `
        <div class="bubble bubble-user bubble-muted"><div class="bubble-text voice-label">${play}Voice message</div></div>
        ${speechNotice(status, Boolean(audio))}`;
      $$("[data-retry-lang]", row).forEach((button) =>
        button.addEventListener("click", () => {
          // Remember the answer, so the next recordings don't stop here again.
          setSpokenLanguage(button.dataset.retryLang);
          toast(`Spoken language set to ${SPOKEN_LANGUAGE_NAMES[button.dataset.retryLang]}`);
          retryMessage(msg.id, button.dataset.retryLang);
        }));
      bindPlay(row, audio);
      return row;
    }

    row.innerHTML = `
      <div class="bubble bubble-user">
        <div class="bubble-text" dir="auto">${messageHtml(msg.text)}</div>${play}
      </div>
      ${analysisRow(msg)}`;
    bindPlay(row, audio);
    bindAnalysis(row, msg);
    return row;
  }

  // Shown only when someone says they may harm themselves (or that a friend
  // might). The directory lists current helplines and hours, which change too
  // often to hard-code a number that might not answer. 1122 is Pakistan's
  // emergency service.
  const HELPLINES = "https://findahelpline.com/countries/pk";
  const SUPPORT_CARD = `<div class="support-card" role="note"><b>You don't have to carry this alone</b>
    <span class="support-links"><a href="${HELPLINES}" target="_blank" rel="noopener noreferrer">Talk to a trained listener</a>
    <a href="tel:1122">1122 <small>if you're in danger</small></a></span></div>`;
  // After "I can't go on": ECHON comforts and asks. No alarm, only a quiet way out.
  const SUPPORT_LINE = `<a class="support-line" href="${HELPLINES}" target="_blank" rel="noopener noreferrer">Prefer a person? Find a trained listener</a>`;

  function revealWords(bubble) {
    const walker = document.createTreeWalker(bubble, NodeFilter.SHOW_TEXT);
    const nodes = [];
    while (walker.nextNode()) nodes.push(walker.currentNode);
    let index = 0;
    nodes.forEach((node) => {
      const parts = document.createDocumentFragment();
      node.textContent.split(/(\s+)/).forEach((word) => {
        if (!word.trim()) { parts.append(word); return; }
        const span = document.createElement("span");
        span.className = "reveal";
        span.style.setProperty("--i", index++);
        span.textContent = word;
        parts.append(span);
      });
      node.replaceWith(parts);
    });
  }

  function speechNotice(status, canRetry) {
    const copy = {
      no_speech: {
        title: "No speech was detected",
        body: "The recording reached ECHON but sounded silent. Check that the right microphone is selected and speak a little closer.",
      },
      language_not_confirmed: {
        title: "Which language did you speak?",
        body: "Detection wasn't sure, so nothing was guessed. Pick one and I'll transcribe the same recording again.",
      },
      unsupported_language: {
        title: "Which language did you speak?",
        body: "Automatic detection heard this as Hindi, which ECHON doesn't support. Urdu, and Urdu mixed with English, are often misheard this way. Pick one and I'll transcribe the same recording again.",
      },
    }[status] || { title: "This recording couldn't be used", body: "Please try again." };
    const actions = status !== "no_speech" && canRetry
      ? `<div class="notice-actions">
           <button class="text-btn" type="button" data-retry-lang="ur">Urdu</button>
           <button class="text-btn" type="button" data-retry-lang="en">English</button>
           <button class="text-btn" type="button" data-retry-lang="mixed">Urdu + English</button>
         </div>
         <p class="notice-fine">Your choice is remembered for the next recordings; change it any time next to the mic.</p>`
      : status !== "no_speech" ? `<p class="notice-fine">Recordings aren't kept after a reload, so please record again with the spoken language set.</p>` : "";
    return `
      <div class="notice" role="status">
        <svg aria-hidden="true"><use href="#i-info"/></svg>
        <div><p class="notice-title">${copy.title}</p><p>${copy.body}</p>${actions}</div>
      </div>`;
  }

  let currentAudio = null;
  let currentPlayButton = null;
  function bindPlay(row, audio) {
    const button = $(".play-btn", row);
    if (!button || !audio) return;
    button.addEventListener("click", (event) => {
      event.stopPropagation();
      if (currentAudio) {
        currentAudio.pause();
        currentPlayButton && currentPlayButton.classList.remove("playing");
        const same = currentPlayButton === button;
        currentAudio = null;
        currentPlayButton = null;
        if (same) return;
      }
      currentAudio = new Audio(audio.url);
      currentPlayButton = button;
      button.classList.add("playing");
      currentAudio.onended = () => {
        button.classList.remove("playing");
        currentAudio = null;
        currentPlayButton = null;
      };
      currentAudio.play().catch(() => button.classList.remove("playing"));
    });
  }

  // ---------- Compact analysis ----------
  const ACT_LABELS = {
    agreement: "Agreement", disagreement: "Disagreement", acknowledgment: "Acknowledgment", thanks: "Thanks",
    greeting: "Greeting", advice_request: "Asking for advice", question: "Question", clarification: "Clarification",
    emotional_disclosure: "Sharing feelings", information: "Sharing information",
  };
  const FEELING_SOURCES = { words: "you said so", model: "from your words", face: "from your face" };
  const STATE_LABELS = { tired: "tired", sleep: "sleepy", hungry: "hungry", unwell: "unwell", busy: "busy" };

  function analysisOf(msg) {
    const data = msg.analysis || {};
    const emotion = data.final_emotion || data.text_top_emotion || null;
    const textInfo = data.text_analysis || {};
    return { data, emotion, textInfo, conversation: data.conversation || null };
  }

  function analysisRow(msg) {
    const { data, emotion, textInfo, conversation } = analysisOf(msg);
    const uncertain = textInfo.uncertain === true && !data.audio_top_emotion;
    // "Sad · lonely"; and when the reading is neutral but the user named a
    // feeling themselves, their own word: "Embarrassed".
    const theirs = data.feeling && data.feeling.source === "words" && emotion === "neutral";
    // "I can't take any more" may score as neutral wording. Never label it so;
    // the details still show the actual reading.
    const heavy = !theirs && String(data.response_strategy).startsWith("crisis") && ["neutral", "happy"].includes(emotion);
    const label = heavy ? "A heavy moment" : theirs ? titleCase(data.feeling.name) : emotion ? titleCase(emotion) : "Unclear";
    const finer = !theirs && !heavy && data.feeling && data.feeling.name;
    const colour = heavy ? "sad" : theirs ? data.feeling.family : emotion;
    const voice = data.audio_top_emotion;
    const words = data.text_top_emotion;
    const disagree = data.disagreement && data.disagreement.should_mention && voice && words && voice !== words;
    const states = (conversation && conversation.physical_states) || [];
    const isOpen = expanded.has(msg.id);
    const hint = disagree
      ? `<span class="meta-note">Voice sounded ${escapeHtml(voice)}, words read ${escapeHtml(words)}</span>`
      : states.length
        ? `<span class="meta-note">Sounds ${states.map((s) => STATE_LABELS[s] || s).join(", ")}</span>`
        : "";
    return `
      <div class="msg-meta">
        <button class="emo-chip emo-${colour || "none"}${uncertain && !theirs ? " is-uncertain" : ""}" type="button"
                aria-expanded="${isOpen}" aria-controls="details-${msg.id}" data-toggle-details>
          <span class="emo-dot" aria-hidden="true"></span>
          <span>${label}${finer ? `<span class="chip-finer"> · ${escapeHtml(finer)}</span>` : ""}${uncertain && !finer && !theirs && !heavy ? '<span class="chip-sub"> · low signal</span>' : ""}</span>
          <svg class="chev" aria-hidden="true"><use href="#i-chev"/></svg>
        </button>
        ${hint}
      </div>
      <div class="details${isOpen ? " open" : ""}" id="details-${msg.id}">
        <div class="details-inner">${detailsBody(msg)}</div>
      </div>`;
  }

  function detailsBody(msg) {
    const { data, textInfo, conversation } = analysisOf(msg);
    const scores = data.fused_emotions && Object.keys(data.fused_emotions).length ? data.fused_emotions : data.text_emotions || {};
    const bars = EMOTIONS.map((emotion) => [emotion, scores[emotion] || 0])
      .sort((a, b) => b[1] - a[1])
      .map(([emotion, value]) => `
        <div class="mini-bar">
          <span>${titleCase(emotion)}</span>
          <div class="bar-track"><div class="bar-fill emo-bg-${emotion}" style="--w:${Math.round(value * 100)}%"></div></div>
          <span class="num">${Math.round(value * 100)}</span>
        </div>`).join("");
    const facts = [];
    if (conversation && conversation.act) facts.push(["Message", ACT_LABELS[conversation.act] || conversation.act]);
    facts.push(["Language", languageName(data.text_language || data.language)]);
    if (data.audio_top_emotion) facts.push(["Voice", titleCase(data.audio_top_emotion)]);
    if (data.text_top_emotion) facts.push(["Words", titleCase(data.text_top_emotion)]);
    if (data.face) facts.push(["Face", titleCase(data.face.top_emotion)]);
    if (data.feeling) facts.push(["Feeling", `${titleCase(data.feeling.name)} (${FEELING_SOURCES[data.feeling.source] || "estimated"})`]);
    const generation = data.response_generation;
    if (generation) facts.push(["Reply by", generation.model ? modelLabel(generation.model) : "Local replies"]);
    const notes = [];
    if (textInfo.evidence === "conversational_tone") notes.push("A short conversational reply — its tone isn't read as an emotion.");
    if (textInfo.evidence === "physical_state") notes.push("Describes a physical state, which isn't treated as an emotion on its own.");
    if (textInfo.evidence === "weak") notes.push("The words carry only a weak emotional signal.");
    if (data.disagreement && data.disagreement.should_mention) notes.push("Voice and words point in different directions.");
    return `
      <dl class="facts">${facts.map(([k, v]) => `<div><dt>${k}</dt><dd>${escapeHtml(v)}</dd></div>`).join("")}</dl>
      <div class="mini-bars">${bars}</div>
      ${notes.map((n) => `<p class="details-note">${escapeHtml(n)}</p>`).join("")}
      <div class="details-foot">
        <span>Relative model scores, not certainties.</span>
        <button class="text-btn" type="button" data-full-analysis>Full analysis</button>
      </div>`;
  }

  function bindAnalysis(row, msg) {
    const toggle = $("[data-toggle-details]", row);
    const panel = $(".details", row);
    if (!toggle || !panel) return;
    toggle.addEventListener("click", () => {
      const open = !panel.classList.contains("open");
      panel.classList.toggle("open", open);
      toggle.setAttribute("aria-expanded", String(open));
      if (open) expanded.add(msg.id); else expanded.delete(msg.id);
    });
    const full = $("[data-full-analysis]", row);
    full && full.addEventListener("click", () => openDetails(msg.analysis));
  }

  function languageName(code) {
    return {
      en: "English", ur: "Urdu", english: "English", urdu: "Urdu (Urdu script)",
      roman_urdu: "Urdu (English letters)", code_switched: "English–Urdu mixed",
      unsupported: "Unsupported language", uncertain: "Not confirmed", unknown: "Unknown",
    }[code] || "Unknown";
  }

  // ---------- Full analysis modal ----------
  const detailsModal = $("#detailsModal");
  $("#modalClose").addEventListener("click", () => detailsModal.close());
  detailsModal.addEventListener("click", (event) => { if (event.target === detailsModal) detailsModal.close(); });

  function topEntry(obj) { return Object.entries(obj || {}).sort((a, b) => b[1] - a[1])[0]; }
  const pct = (value) => (value == null ? "—" : `${(value * 100).toFixed(1)}%`);

  function openDetails(data) {
    if (!data) return;
    $("#finalEmotion").textContent = titleCase(data.final_emotion || data.text_top_emotion) || "Unclear";
    const score = data.final_confidence ?? data.text_confidence;
    $("#finalConfidence").textContent = score == null ? "No reliable signal" : `Relative score ${Math.round(score * 100)}% (uncalibrated)`;
    $("#conflictSummary").textContent = data.conflict_type === "none"
      ? "Voice and words agree."
      : data.conflict_type === "voice_text_disagreement"
        ? `Voice and words disagree (strength ${Math.round((data.conflict_strength || 0) * 100)}%).`
        : data.conflict_type === "audio_unavailable" || !data.audio_emotions || !Object.keys(data.audio_emotions).length
          ? "Text only — no voice signal for this message."
          : `Signal status: ${String(data.conflict_type || "unavailable").replaceAll("_", " ")}.`;

    const voice = topEntry(data.audio_emotions);
    const text = topEntry(data.text_emotions);
    $("#voiceTop").textContent = voice ? `${titleCase(voice[0])} · ${Math.round(voice[1] * 100)}%` : "—";
    $("#textTop").textContent = text ? `${titleCase(text[0])} · ${Math.round(text[1] * 100)}%` : "—";
    const seen = data.face;
    $("#faceTop").textContent = seen ? `${titleCase(seen.top_emotion)} · ${Math.round(seen.confidence * 100)}%` : "—";
    $("#faceBox").textContent = !seen ? "The camera was off for this message."
      : `${EMOTIONS.map((e) => [e, seen.emotions[e]]).sort((a, b) => b[1] - a[1]).slice(0, 3)
        .map(([e, v]) => `${titleCase(e)} ${Math.round(v * 100)}%`).join(", ")} · face visible ${Math.round(seen.coverage * 100)}% of the time · ` +
        (seen.agrees == null ? "nothing to compare with" : seen.agrees ? "matches your words or voice" : "differs from your words and voice");
    $("#languageValue").textContent = languageName(data.text_language || data.language);
    $("#actValue").textContent = data.conversation ? (ACT_LABELS[data.conversation.act] || data.conversation.act) : "—";
    $("#transcriptBox").textContent = data.transcript || data.message || "No transcript";

    const scores = data.fused_emotions && Object.keys(data.fused_emotions).length ? data.fused_emotions : data.text_emotions || {};
    $("#barsContainer").innerHTML = EMOTIONS.map((e) => [e, scores[e] || 0]).sort((a, b) => b[1] - a[1]).map(([label, value]) => `
      <div class="bar-row">
        <div class="bar-label"><span>${titleCase(label)}</span><span>${Math.round(value * 100)}%</span></div>
        <div class="bar-track"><div class="bar-fill emo-bg-${label}" style="--w:${Math.round(value * 100)}%"></div></div>
      </div>`).join("");

    const labels = (data.text_analysis && data.text_analysis.model_labels) || [];
    $("#modelLabels").innerHTML = labels.length
      ? labels.map((l) => `<span class="chip">${escapeHtml(l.label)} <b>${l.score.toFixed(2)}</b></span>`).join("")
      : '<span class="muted">Not available for this message.</span>';

    renderFusion(data.fusion_diagnostic);
    renderVocalProfile(data.vocal_profile);
    const quality = data.audio_quality;
    $("#audioQualityBox").textContent = !quality
      ? "Text message — no audio."
      : (quality.quality_flags || []).length
        ? `Flags: ${quality.quality_flags.join(", ").replaceAll("_", " ")} · reliability ${Math.round((quality.reliability || 0) * 100)}%`
        : `Clear recording · ${quality.duration_seconds || 0}s · ${quality.window_count || 0} analysis window(s)`;
    detailsModal.showModal();
    detailsModal.scrollTop = 0;
  }

  function renderFusion(diagnostic) {
    const container = $("#fusionBreakdownContainer");
    if (!diagnostic) {
      container.innerHTML = '<p class="muted">Fusion breakdown is unavailable for this saved result.</p>';
      return;
    }
    const raw = diagnostic.raw_weights || {};
    const normalized = diagnostic.normalized_weights || {};
    const audioOn = diagnostic.available && diagnostic.available.audio === true;
    const textOn = diagnostic.available && diagnostic.available.text === true;
    const seen = diagnostic.face;
    container.innerHTML = `
      <div class="stat-grid stat-grid-2">
        <div class="stat"><span class="stat-label">Audio weight</span><span class="stat-value">${pct(normalized.audio)}${raw.audio != null ? ` <small>(raw ${pct(raw.audio)})</small>` : ""}</span></div>
        <div class="stat"><span class="stat-label">Text weight</span><span class="stat-value">${pct(normalized.text)}${raw.text != null ? ` <small>(raw ${pct(raw.text)})</small>` : ""}</span></div>
        ${seen ? `<div class="stat"><span class="stat-label">Face weight</span><span class="stat-value">${pct(seen.weight)}</span></div>` : ""}
      </div>
      <div class="table-wrap"><table class="fusion-table">
        <thead><tr><th>Emotion</th><th>Audio</th><th>Text</th><th>Audio contrib.</th><th>Text contrib.</th>${seen ? "<th>Face contrib.</th>" : ""}<th>Fused</th></tr></thead>
        <tbody>${EMOTIONS.map((e) => `<tr><td>${titleCase(e)}</td>
          <td>${pct(audioOn ? diagnostic.audio_scores?.[e] : null)}</td><td>${pct(textOn ? diagnostic.text_scores?.[e] : null)}</td>
          <td>${pct(audioOn ? diagnostic.audio_contributions?.[e] : null)}</td><td>${pct(textOn ? diagnostic.text_contributions?.[e] : null)}</td>
          ${seen ? `<td>${pct(seen.contributions[e])}</td>` : ""}
          <td>${pct(diagnostic.fused_scores?.[e])}</td></tr>`).join("")}</tbody>
      </table></div>
      ${diagnostic.highest ? `<p class="muted fusion-explain"><b>${titleCase(diagnostic.highest.emotion)}</b> ranked highest at ${pct(diagnostic.highest.score)}${diagnostic.second_highest ? `, ahead of ${titleCase(diagnostic.second_highest.emotion)} at ${pct(diagnostic.second_highest.score)} (margin ${pct(diagnostic.margin)})` : ""}.</p>` : ""}`;
  }

  function renderVocalProfile(profile) {
    const labels = { pitch: "Pitch", energy: "Energy", speech_rate: "Speech rate", voice_variation: "Voice variation", pauses: "Pauses" };
    const container = $("#vocalProfileContainer");
    const entries = Object.entries(profile || {});
    if (!entries.length) {
      container.innerHTML = '<p class="muted">Text message — no vocal profile.</p>';
      return;
    }
    container.innerHTML = entries.map(([key, d]) => `
      <div class="vocal-row">
        <div class="bar-label"><span>${labels[key] || key}</span><span>${d.value == null ? "—" : `${d.value} ${d.unit}`}</span></div>
        <div class="vocal-track">${d.percent == null ? "" : `<span class="vocal-marker" style="left:${d.percent}%"></span>`}</div>
      </div>`).join("");
  }

  // ---------- Reply model (GET /llm/status) ----------
  // Which Groq model, or the local response system, wrote the latest reply.
  const LLM_STATUS_URL = `${API_BASE}/llm/status`;
  const modelModal = $("#modelModal");
  let modelState = null;
  const MODEL_STATUS_TEXT = { available: "Available", rate_limited: "Rate-limited", unavailable: "Unavailable", unknown: "Unknown" };

  function modelLabel(id) {
    if (!id) return "—";
    if (id === "local") return "Local replies";
    const name = id.split("/").pop();
    const size = name.match(/^gpt-oss-(\d+)b$/i);
    return size ? `GPT-OSS ${size[1]}B` : name;
  }

  function whenText(iso) {
    return iso ? new Date(iso).toLocaleString([], { dateStyle: "medium", timeStyle: "short" }) : "—";
  }

  function durationText(seconds) {
    if (seconds == null) return "—";
    const s = Math.round(seconds);
    if (s < 60) return `${s} s`;
    const h = Math.floor(s / 3600), m = Math.round((s % 3600) / 60);
    return h ? `${h} h ${m} min` : `${m} min`;
  }

  // The model that wrote the latest reply; before any reply since the server
  // started, the one that would answer next.
  function currentModel(state) {
    if (state.active_model) return { id: state.active_model, measured: true };
    if (!state.provider_enabled) return { id: "local", measured: false };
    const next = state.models.find((m) => m.status !== "rate_limited" && m.status !== "unavailable");
    return { id: next ? next.model : "local", measured: false };
  }

  const modelKind = (state, id) => (id === "local" ? "local" : id === state.primary_model ? "primary" : "backup");

  function renderModelBadge(state) {
    const { id, measured } = currentModel(state);
    const kind = modelKind(state, id);
    const text = modelLabel(id) + (kind === "backup" ? " · backup" : "");
    $$("[data-model-badge]").forEach((badge) => {
      badge.hidden = false;
      badge.dataset.kind = kind;
      $(".model-badge-text", badge).textContent = text;
      badge.title = measured ? "Wrote the latest reply. Click for details." : "No reply yet since the server started; this would answer next.";
      badge.setAttribute("aria-label", `Replies by ${text}. Open reply model details`);
    });
  }

  function countsText(counts) {
    return `${counts.sent_to_groq} sent · ${counts.success} answered · ${counts.rejected} rejected · ` +
      `${counts.rate_limited} rate-limited · ${counts.error} failed`;
  }

  function modelCard(model) {
    const reported = model.groq_reported;
    const limit = model.last_rate_limit;
    const lines = [model.status_detail];
    if (reported && reported.requests_per_day_limit != null) {
      const tokens = reported.tokens_per_minute_limit != null ? ` · ${reported.tokens_per_minute_limit} tokens/min` : "";
      lines.push(`Groq reported ${reported.requests_per_day_remaining} of ${reported.requests_per_day_limit} daily requests left` +
        ` (full refill in ${durationText(reported.requests_full_reset_seconds)})${tokens} · as of ${whenText(reported.observed_at)}`);
    } else {
      lines.push("Groq has not reported this model's limits since the server started.");
    }
    if (limit) {
      lines.push(`Last rate limit: ${whenText(limit.at)}${limit.limit_name ? ` (${limit.limit_name})` : ""}` +
        (model.paused_seconds ? ` · paused ${durationText(model.paused_seconds)} more` : ""));
    }
    lines.push(`This server today (UTC): ${countsText(model.app_observed.today_utc)}`);
    lines.push(`Last 24 hours: ${countsText(model.app_observed.last_24h)}`);
    return `
      <div class="model-card">
        <div class="model-card-head">
          <span><span class="model-card-name">${escapeHtml(modelLabel(model.model))}</span><span class="model-role">${model.role}</span></span>
          <span class="status-pill" data-status="${model.status}">${MODEL_STATUS_TEXT[model.status] || model.status}</span>
        </div>
        <p class="model-id">${escapeHtml(model.model)}</p>
        ${lines.map((line) => `<p>${escapeHtml(line)}</p>`).join("")}
      </div>`;
  }

  function renderModelPanel(state) {
    const { id, measured } = currentModel(state);
    const kind = modelKind(state, id);
    const active = state.models.find((m) => m.model === state.active_model);
    $("#modelModalTitle").textContent = modelLabel(id) + (kind === "backup" ? " (backup)" : "");
    $("#modelModalSub").textContent = (kind === "local" ? "Local response system" : "Groq") + " · " +
      (measured ? `wrote the latest reply (${whenText(state.last_reply && state.last_reply.at)})` : "no reply since the server started; would answer next");
    const note = $("#modelModalNote");
    note.hidden = !state.fallback_active;
    note.textContent = kind === "local"
      ? `Using local replies: ${state.fallback_reason || "Groq is not available"}.`
      : `Using the backup model: ${state.fallback_reason || "the primary model was bypassed"}.`;
    const fallbackStatus = !state.active_model ? "—" : kind === "primary" ? "Not in use — primary model answering"
      : kind === "backup" ? "Backup model in use" : "Local replies in use";
    const sw = state.last_switch;
    const facts = [
      ["Active model", state.active_model ? modelLabel(state.active_model) : "No reply yet"],
      ["Provider", state.active_provider === "groq" ? "Groq" : state.active_provider === "local" ? "Local" : "—"],
      ["Primary model", modelLabel(state.primary_model)],
      ["Backup model", state.backup_models.length ? state.backup_models.map(modelLabel).join(", ") : "None configured"],
      ["Model status", active ? MODEL_STATUS_TEXT[active.status] : state.active_model === "local" ? "Not a Groq model" : "—"],
      ["Fallback status", fallbackStatus],
      ["Fallback reason", state.fallback_reason || "—"],
      ["Last successful model", state.last_successful_model ? `${modelLabel(state.last_successful_model)} · ${whenText(state.last_successful_at)}` : "None yet"],
      ["Last switch", sw ? `${whenText(sw.at)} · ${modelLabel(sw.from)} → ${modelLabel(sw.to)}` : "None yet"],
      ["Local replies today (UTC)", String(state.local_replies_today_utc)],
    ];
    $("#modelFacts").innerHTML = facts.map(([k, v]) => `<div><dt>${k}</dt><dd>${escapeHtml(v)}</dd></div>`).join("");
    $("#modelCards").innerHTML = state.models.map(modelCard).join("");
    $("#modelCountsNote").textContent = "Request counts are application-observed: requests this ECHON server sent since it " +
      "last started. They are not your Groq account's usage, which can include other apps. \"Groq reported\" values come " +
      "from Groq's own response headers and cover the whole account at that moment.";
    $("#modelUpdated").textContent = `Updated ${whenText(state.generated_at)}`;
  }

  function refreshModelStatus() {
    return fetch(LLM_STATUS_URL)
      .then((r) => (r.ok ? r.json() : Promise.reject(new Error(`HTTP ${r.status}`))))
      .then((state) => {
        modelState = state;
        renderModelBadge(state);
        if (modelModal.open) renderModelPanel(state);
      })
      .catch(() => {});
  }

  $$("[data-model-badge]").forEach((badge) => badge.addEventListener("click", () => {
    if (modelState) renderModelPanel(modelState);
    modelModal.showModal();
    modelModal.scrollTop = 0;
    refreshModelStatus();
  }));
  $("#modelModalClose").addEventListener("click", () => modelModal.close());
  $("#modelRefresh").addEventListener("click", refreshModelStatus);
  modelModal.addEventListener("click", (event) => { if (event.target === modelModal) modelModal.close(); });

  // ---------- Hands-free conversation ----------
  // Listen, stop by itself when the user pauses, reply aloud, listen again.
  const live = { on: false, wakeUp: null };
  const liveModal = $("#liveModal");
  const liveStatus = $("#liveStatus");
  const PAUSE_MS = 1500;          // silence that ends a turn
  const NOTHING_HEARD_MS = 12000; // give up listening and wait for a tap

  const liveView = makeView(liveModal, "conversation", "");
  liveView.button = $("#liveEchoBtn");
  const baseLevel = liveView.onLevel;
  liveView.onTick = () => {};
  liveView.setStatus = () => {};
  liveView.onLevel = (level) => {
    baseLevel(level);
    if (recorder.state !== "recording" || recorder.view !== liveView) return;
    const now = performance.now();
    live.floor = Math.min(live.floor * 1.004 + 0.0002, Math.max(level, 0.01));
    if (level > Math.max(0.09, live.floor * 2.4)) {
      live.loudFrames += 1;
      live.lastLoud = now;
      if (live.loudFrames > 6) live.heard = true;
    }
    if (live.heard && now - live.lastLoud > PAUSE_MS) recorder.stop();
    else if (!live.heard && now - live.began > NOTHING_HEARD_MS) recorder.cancel();
  };

  function resetLiveEar() {
    Object.assign(live, { heard: false, loudFrames: 0, floor: 0.05, began: performance.now(), lastLoud: performance.now() });
  }
  function showCaptions(you, reply) {
    $("#liveYou").innerHTML = you ? messageHtml(you) : "";
    $("#liveEchon").innerHTML = reply ? messageHtml(reply) : "";
    if (reply) revealWords($("#liveEchon"));
  }
  const waitForTap = (text) => new Promise((resolve) => { liveStatus.textContent = text; live.wakeUp = resolve; });

  async function startLive() {
    if (live.on || recorder.busy || hasPending(getChat(currentChatId))) return;
    if (!currentChatId) openChat(createChat().id);
    live.on = true;
    voice.stop();
    showCaptions("", "");
    $("#liveChoices").hidden = true;
    liveModal.showModal();
    restoreFace();
    while (live.on) {
      let result = null;
      resetLiveEar();
      liveStatus.textContent = "Listening…";
      try {
        result = await recorder.start(liveView);
      } catch (error) {
        recorder.done();
        if (!live.on) break;
        if (error.code === "too_short") continue;
        await waitForTap(error.code === "cancelled" ? "I'm here. Tap me when you want to talk." : error.message);
        continue;
      }
      recorder.done();
      if (!live.on) break;
      liveStatus.textContent = "Thinking…";
      let msg = await sendVoiceMessage(currentChatId, result, { source: "conversation" });
      if (live.on && msg && msg.status === "done" && ["language_not_confirmed", "unsupported_language"].includes(msg.speechStatus)) {
        const language = await askLiveLanguage();
        if (language && live.on) msg = await sendVoiceMessage(currentChatId, null, { existingMsg: msg, languageOverride: language });
      }
      if (!live.on) break;
      if (!msg || msg.status === "error") { await waitForTap(`${(msg && msg.error) || "Something went wrong."} Tap me to try again.`); continue; }
      if (msg.speechStatus !== "ok") { showCaptions("", "I didn't catch that. Once more?"); continue; }
      const messages = getChat(currentChatId).messages;
      const reply = messages[messages.indexOf(msg) + 1];
      showCaptions(msg.text, reply.text);
      if (reply.strategy === "crisis" || reply.strategy === "crisis_comfort") {
        $("#liveChoices").innerHTML = reply.strategy === "crisis" ? SUPPORT_CARD : SUPPORT_LINE;
        $("#liveChoices").hidden = false;
      }
      liveStatus.textContent = soundOn ? "Tap me to jump in" : "";
      if (soundOn) await speakReply(reply);
      else await new Promise((resolve) => { live.wakeUp = resolve; setTimeout(resolve, 1400 + reply.text.length * 45); });
      live.wakeUp = null;
    }
  }
  function askLiveLanguage() {
    const box = $("#liveChoices");
    liveStatus.textContent = "Which language was that?";
    box.hidden = false;
    box.innerHTML = ["ur", "en", "mixed"].map((code) => `<button class="text-btn" type="button" data-code="${code}">${SPOKEN_LANGUAGE_NAMES[code]}</button>`).join("");
    return new Promise((resolve) => {
      const done = (code) => { box.hidden = true; live.wakeUp = null; resolve(code); };
      live.wakeUp = () => done(null);
      $$("[data-code]", box).forEach((button) => button.addEventListener("click", () => { setSpokenLanguage(button.dataset.code); done(button.dataset.code); }));
    });
  }
  function stopLive() {
    live.on = false;
    voice.stop();
    if (recorder.busy && recorder.view === liveView) recorder.cancel();
    if (live.wakeUp) live.wakeUp();
    live.wakeUp = null;
    restoreFace();
  }
  liveView.button.addEventListener("click", () => {
    if (recorder.state === "recording") { if (live.heard) recorder.stop(); else echos.live.poke(); return; }
    if (echos.live.state === "speaking") { voice.stop(); return; }
    if (live.wakeUp) { const resume = live.wakeUp; live.wakeUp = null; resume(); }
  });
  $("#liveEnd").addEventListener("click", () => liveModal.close());
  liveModal.addEventListener("close", stopLive);
  $("#startLiveBtn").addEventListener("click", () => { currentChatId = null; startLive(); });
  $("#chatLiveBtn").addEventListener("click", startLive);

  // ---------- Mirror game, breathing, dialogs ----------
  $$("dialog [data-close]").forEach((button) => button.addEventListener("click", () => button.closest("dialog").close()));
  let gameStartedCamera = false;
  window.EchonPlay.initMirror({
    ensureFace: async () => { const was = face.active; const ok = await ensureFace(); gameStartedCamera = gameStartedCamera || (ok && !was); return ok; },
    placeFace,
    restoreFace: () => {
      // The camera goes off again unless it was already on before the game.
      if (gameStartedCamera) face.stop();
      gameStartedCamera = false;
      restoreFace();
      setMood(moodOf(currentChatId && lastAnalysis));
    },
    onWin: () => window.EchonPlay.party(),
  });
  window.EchonPlay.initBreathe({ onEnd: () => say("idle") });

  // ---------- Startup ----------
  refreshModelStatus();
  fetch(STATUS_URL)
    .then((r) => r.json())
    .then((status) => {
      const notice = $("#llmNotice");
      if (status.groq_transcription) {
        notice.textContent = status.llm_replies
          ? "Replies and transcription use external models (Groq). Your message, recent conversation, and recordings in a language you chose are sent to it."
          : "Transcription uses an external model (Groq). Recordings in a language you chose are sent to it.";
      }
      notice.hidden = !(status.llm_replies || status.groq_transcription);
    })
    .catch(() => {});

  renderInbox();
  renderSignals();
  updateComposer();
  homeView.setStatus(homeView.idleText);
})();
