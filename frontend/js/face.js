/*
 * ECHON facial expression reading (opt-in, entirely on this device).
 *
 * The camera picture never leaves the browser. MediaPipe Face Landmarker turns
 * each frame into 52 facial movements ("smile left", "brow down"...), and a
 * small model trained for ECHON (js/face-model.json) turns those movements into
 * six expression scores plus how surprised the face looks. Only those numbers
 * are sent with a message.
 *
 * On a laptop with an infrared camera, tools/infrared_camera.py can supply
 * infrared frames instead of the normal camera's; the reading is the same.
 *
 * window.EchonFace: start(video), stop(), subscribe(fn), beginWindow(),
 *   summarize() -> {emotions, surprise, frames, coverage} | null
 */
(function () {
  "use strict";

  const EMOTIONS = ["angry", "disgust", "fearful", "happy", "neutral", "sad"];
  const VENDOR = new URL("vendor/mediapipe/", document.baseURI).href;
  const FRAME_MS = 110;         // ~9 readings a second is plenty for expressions
  const WINDOW_MS = 12000;      // how far back a typed message looks
  const SMOOTHING = 0.32;
  const INFRARED = "http://127.0.0.1:8766";
  const INFRARED_KEY = "echon_infrared"; // "on" or "off" once the user has chosen

  let landmarker = null;
  let model = null;
  let stream = null;
  let video = null;
  let timer = null;
  let smoothed = null;
  let surprise = 0;
  let readings = [];
  let windowStart = 0;
  let generation = 0;
  let source = null;            // "infrared" or "camera"
  const listeners = new Set();

  const MOVEMENTS = [
    [["mouthSmileLeft", "mouthSmileRight"], "smiling", 0.35],
    [["browInnerUp"], "raised inner brows", 0.4],
    [["browDownLeft", "browDownRight"], "lowered brows", 0.35],
    [["eyeWideLeft", "eyeWideRight"], "wide eyes", 0.25],
    [["jawOpen"], "open mouth", 0.3],
    [["mouthFrownLeft", "mouthFrownRight"], "mouth corners down", 0.2],
    [["noseSneerLeft", "noseSneerRight"], "wrinkled nose", 0.15],
    [["mouthPressLeft", "mouthPressRight"], "pressed lips", 0.35],
    [["eyeSquintLeft", "eyeSquintRight"], "narrowed eyes", 0.5],
  ];

  /** The chosen face points in the face's own frame, so that head position,
   *  distance and turn drop out. Same arithmetic as face_points() in
   *  ml/scripts/extract_face_features.py. */
  function facePoints(landmarks, width, height) {
    const at = (i) => [landmarks[i].x * width, landmarks[i].y * height, landmarks[i].z * width];
    const minus = (a, b) => [a[0] - b[0], a[1] - b[1], a[2] - b[2]];
    const dot = (a, b) => a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
    const scaled = (a, k) => [a[0] * k, a[1] * k, a[2] * k];
    const left = at(33), right = at(263);
    const eyes = minus(right, left);
    const unit = Math.sqrt(dot(eyes, eyes)) || 1;
    const xAxis = scaled(eyes, 1 / unit);
    const down = minus(at(2), at(168));
    let yAxis = minus(down, scaled(xAxis, dot(down, xAxis)));
    yAxis = scaled(yAxis, 1 / (Math.sqrt(dot(yAxis, yAxis)) || 1));
    const zAxis = [xAxis[1] * yAxis[2] - xAxis[2] * yAxis[1], xAxis[2] * yAxis[0] - xAxis[0] * yAxis[2],
      xAxis[0] * yAxis[1] - xAxis[1] * yAxis[0]];
    const middle = scaled([left[0] + right[0], left[1] + right[1], left[2] + right[2]], 0.5);
    return model.points.flatMap((i) => {
      const p = minus(at(i), middle);
      return [dot(p, xAxis) / unit, dot(p, yAxis) / unit, dot(p, zAxis) / unit];
    });
  }

  function classify(shapes, landmarks, width, height) {
    // Same arithmetic as ml/scripts/train_face_model.py: standardise, one
    // hidden layer with ReLU, softmax.
    let x = model.features.map((name) => shapes[name] || 0);
    if (model.points) x = x.concat(facePoints(landmarks, width, height));
    x = x.map((value, i) => (value - model.mean[i]) / model.scale[i]);
    model.layers.forEach((layer, depth) => {
      const out = layer.bias.map((bias, j) => {
        let sum = bias;
        for (let i = 0; i < x.length; i++) sum += x[i] * layer.weights[i][j];
        return sum;
      });
      x = depth < model.layers.length - 1 ? out.map((v) => Math.max(0, v)) : out;
    });
    const logits = x.map((v) => v / (model.temperature || 1));
    const top = Math.max(...logits);
    const exp = logits.map((v) => Math.exp(v - top));
    const total = exp.reduce((a, b) => a + b, 0);
    // "surprise" is its own class in the network and counts towards neutral.
    const scores = Object.fromEntries(EMOTIONS.map((e) => [e, 0]));
    model.labels.forEach((label, i) => { scores[(model.merge && model.merge[label]) || label] += exp[i] / total; });
    const surprised = model.labels.indexOf("surprise");
    // Kept beside the six scores, not as a seventh: it is part of neutral above.
    Object.defineProperty(scores, "surprise", { value: surprised < 0 ? 0 : exp[surprised] / total, enumerable: false });
    return scores;
  }

  function describe(shapes) {
    return MOVEMENTS
      .map(([names, label, threshold]) => [label, names.reduce((s, n) => s + (shapes[n] || 0), 0) / names.length, threshold])
      .filter(([, value, threshold]) => value >= threshold)
      .sort((a, b) => b[1] / b[2] - a[1] / a[2])
      .slice(0, 2).map(([label]) => label);
  }

  async function load() {
    if (landmarker) return;
    const [{ FaceLandmarker, FilesetResolver }, weights] = await Promise.all([
      import(`${VENDOR}vision_bundle.mjs`),
      fetch(new URL("js/face-model.json", document.baseURI)).then((r) => {
        if (!r.ok) throw new Error("face model missing");
        return r.json();
      }),
    ]);
    model = weights;
    const files = await FilesetResolver.forVisionTasks(`${VENDOR}wasm`);
    const create = (delegate) => FaceLandmarker.createFromOptions(files, {
      baseOptions: { modelAssetPath: `${VENDOR}face_landmarker.task`, delegate },
      runningMode: "VIDEO", numFaces: 1, outputFaceBlendshapes: true,
    });
    landmarker = await create("GPU").catch(() => create("CPU"));
  }

  function emit(state) { listeners.forEach((fn) => fn(state)); }

  function tick() {
    if (!stream || !video) return;
    if (video.readyState >= 2 && !document.hidden) {
      const now = performance.now();
      let result = null;
      try { result = landmarker.detectForVideo(video, now); } catch (_) { /* a dropped frame */ }
      const categories = result && result.faceBlendshapes && result.faceBlendshapes[0];
      if (categories) {
        const shapes = {};
        categories.categories.forEach((c) => { shapes[c.categoryName] = c.score; });
        const scores = classify(shapes, result.faceLandmarks[0], video.videoWidth, video.videoHeight);
        smoothed = smoothed
          ? Object.fromEntries(EMOTIONS.map((e) => [e, smoothed[e] + (scores[e] - smoothed[e]) * SMOOTHING]))
          : { ...scores };
        surprise += (scores.surprise - surprise) * SMOOTHING;
        readings.push({ at: now, scores });
        emit({ face: true, scores: { ...smoothed }, surprise, landmarks: result.faceLandmarks[0], movements: describe(shapes) });
      } else {
        readings.push({ at: now, scores: null });
        smoothed = null;
        emit({ face: false });
      }
      readings = readings.filter((r) => now - r.at < 65000);
    }
    timer = setTimeout(tick, FRAME_MS);
  }

  /** The infrared helper on this computer, or null. Asked by itself only when
   *  ECHON runs on this computer too; a public site would make the browser ask
   *  for local network access, so there the user has to choose it first. */
  async function findInfrared() {
    // Opening ECHON once with ?infrared=on (or off) is how the choice is made.
    let choice = new URLSearchParams(location.search).get("infrared");
    try {
      if (["on", "off"].includes(choice)) localStorage.setItem(INFRARED_KEY, choice);
      else choice = localStorage.getItem(INFRARED_KEY);
    } catch (_) { /* private window */ }
    const local = ["localhost", "127.0.0.1"].includes(location.hostname);
    if (choice === "off" || (!local && choice !== "on")) return null;
    try {
      const reply = await fetch(`${INFRARED}/status`, { signal: AbortSignal.timeout(local ? 600 : 15000) });
      const status = await reply.json();
      return status.infrared ? status : null;
    } catch (_) { return null; }
  }

  /** Infrared frames as a normal video stream, so everything after this point
   *  is the same as for the usual camera. */
  async function openInfrared() {
    const canvas = document.createElement("canvas");
    const ctx = canvas.getContext("2d");
    const draw = async (patience) => {
      const reply = await fetch(`${INFRARED}/frame`, { signal: AbortSignal.timeout(patience) });
      if (!reply.ok) throw new Error("infrared_unavailable");
      const width = Number(reply.headers.get("X-Width")), height = Number(reply.headers.get("X-Height"));
      const grey = new Uint8Array(await reply.arrayBuffer());
      if (!width || grey.length !== width * height) throw new Error("infrared_unavailable");
      const picture = new ImageData(width, height);
      for (let i = 0, j = 0; i < grey.length; i++, j += 4) {
        picture.data[j] = picture.data[j + 1] = picture.data[j + 2] = grey[i];
        picture.data[j + 3] = 255;
      }
      if (canvas.width !== width || canvas.height !== height) { canvas.width = width; canvas.height = height; }
      ctx.putImageData(picture, 0, 0);
    };
    await draw(12000); // turning the camera on takes a moment
    const opened = canvas.captureStream(15);
    const track = opened.getVideoTracks()[0];
    let misses = 0;
    (async () => {
      while (track.readyState === "live") {
        const began = performance.now();
        try { await draw(3000); misses = 0; } catch (_) { misses += 1; }
        if (misses >= 5) { if (stream === opened) stop(); break; }
        await new Promise((resolve) => setTimeout(resolve, Math.max(10, FRAME_MS - (performance.now() - began))));
      }
      fetch(`${INFRARED}/stop`).catch(() => {}); // it also stops by itself
    })();
    return opened;
  }

  async function openCamera() {
    if (!navigator.mediaDevices || !navigator.mediaDevices.getUserMedia) {
      throw new Error("The camera needs a secure page (https or localhost).");
    }
    try {
      return await navigator.mediaDevices.getUserMedia({
        video: { facingMode: "user", width: { ideal: 640 }, height: { ideal: 480 } }, audio: false });
    } catch (error) {
      throw new Error({
        NotAllowedError: "Camera access is blocked. Allow it from the icon next to the address bar, then try again.",
        NotFoundError: "No camera was found.",
        NotReadableError: "The camera is busy in another app.",
      }[error && error.name] || "The camera could not be started.");
    }
  }

  async function start(target) {
    const mine = ++generation;
    let opened = null;
    if (await findInfrared()) opened = await openInfrared().catch(() => null);
    const from = opened ? "infrared" : "camera";
    if (!opened) opened = await openCamera();
    try {
      await load();
    } catch (_) {
      opened.getTracks().forEach((t) => t.stop());
      throw new Error("Face reading could not be loaded. Check the connection and try again.");
    }
    if (mine !== generation) { opened.getTracks().forEach((t) => t.stop()); return false; }
    stream = opened;
    source = from;
    video = target;
    video.srcObject = stream;
    await video.play().catch(() => {});
    readings = [];
    smoothed = null;
    windowStart = 0;
    tick();
    return true;
  }

  function stop() {
    generation += 1;
    clearTimeout(timer);
    if (stream) stream.getTracks().forEach((t) => t.stop());
    if (video) video.srcObject = null;
    stream = null;
    source = null;
    readings = [];
    smoothed = null;
    emit({ face: false, stopped: true });
  }

  /** Average expression since beginWindow() (or the last few seconds). */
  function summarize() {
    if (!stream || !readings.length) return null;
    const now = performance.now();
    const from = windowStart || now - WINDOW_MS;
    windowStart = 0;
    const recent = readings.filter((r) => r.at >= from);
    const seen = recent.filter((r) => r.scores);
    if (seen.length < 5) return null;
    // Expressive moments count for more than the resting face between them.
    const total = Object.fromEntries(EMOTIONS.map((e) => [e, 0]));
    let weightSum = 0;
    // The strongest second of surprise: it is over quickly by nature.
    const surprises = seen.map(({ scores }) => scores.surprise).sort((a, b) => b - a).slice(0, 8);
    seen.forEach(({ scores }) => {
      const weight = 0.35 + (1 - scores.neutral);
      weightSum += weight;
      EMOTIONS.forEach((e) => { total[e] += scores[e] * weight; });
    });
    return {
      emotions: Object.fromEntries(EMOTIONS.map((e) => [e, +(total[e] / weightSum).toFixed(4)])),
      surprise: +(surprises.reduce((a, b) => a + b, 0) / surprises.length).toFixed(4),
      frames: seen.length,
      coverage: +(seen.length / recent.length).toFixed(3),
    };
  }

  window.EchonFace = {
    EMOTIONS, start, stop, summarize,
    get active() { return Boolean(stream); },
    get source() { return source; },
    subscribe(fn) { listeners.add(fn); return () => listeners.delete(fn); },
    beginWindow() { windowStart = performance.now(); },
    _test: { findInfrared, classify: (weights, ...input) => { model = weights; return classify(...input); } },
  };
})();
