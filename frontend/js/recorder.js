/*
 * ECHON shared voice recorder.
 *
 * One implementation for every microphone button (home page and the
 * conversation composer): permission handling, MediaRecorder setup, chunk
 * collection, MIME selection, blob validation, live level metering, and the
 * recording lifecycle. Each button gets a "view" (the DOM it updates); only
 * one recording can be active at a time.
 *
 * States: idle -> requesting -> recording -> processing -> idle | error
 *
 * Diagnostics: every recording logs one structured console.debug line
 * ("[echon-audio]") with sizes and timings only — never audio or text.
 */
(function () {
  "use strict";

  const MAX_SECONDS = 60;
  const MIN_BYTES = 1200;          // smaller blobs carry no usable audio
  const MIN_DURATION_MS = 600;     // shorter taps are treated as accidental
  const TIMESLICE_MS = 250;        // collect chunks while recording, not only at stop

  // Preferred containers, in order. The backend accepts webm, ogg, and mp4/m4a.
  const MIME_CANDIDATES = [
    ["audio/webm;codecs=opus", "webm"],
    ["audio/webm", "webm"],
    ["audio/ogg;codecs=opus", "ogg"],
    ["audio/mp4", "m4a"],
  ];

  function pickMime() {
    if (!window.MediaRecorder || !MediaRecorder.isTypeSupported) return ["", "webm"];
    for (const [mime, ext] of MIME_CANDIDATES) {
      if (MediaRecorder.isTypeSupported(mime)) return [mime, ext];
    }
    return ["", "webm"];
  }

  const PERMISSION_HELP =
    "Microphone access is blocked. Click the lock or site-settings icon next to the address bar, " +
    "allow the microphone for this page, then try again.";

  function permissionMessage(error) {
    const name = error && error.name;
    if (name === "NotAllowedError" || name === "SecurityError") return PERMISSION_HELP;
    if (name === "NotFoundError" || name === "OverconstrainedError")
      return "No microphone was found. Connect one and try again.";
    if (name === "NotReadableError")
      return "The microphone is busy in another app. Close it and try again.";
    return "The microphone could not be started. Please try again.";
  }

  class RecorderError extends Error {
    constructor(code, message) {
      super(message);
      this.code = code;
    }
  }

  class VoiceRecorder {
    constructor() {
      this.state = "idle";
      this.view = null;
      this.stream = null;
      this.mediaRecorder = null;
      this.chunks = [];
      this.startedAt = 0;
      this.timer = null;
      this.audioContext = null;
      this.analyser = null;
      this.levelFrame = null;
      this.cancelled = false;
      this.listeners = new Set();
    }

    onChange(fn) {
      this.listeners.add(fn);
      return () => this.listeners.delete(fn);
    }

    _emit() {
      this.listeners.forEach((fn) => fn(this.state, this.view));
    }

    _setState(state) {
      this.state = state;
      this._emit();
    }

    get busy() {
      return this.state === "requesting" || this.state === "recording";
    }

    /**
     * Start recording for `view`. Resolves with {blob, extension, mimeType,
     * durationMs} when the user stops, or rejects with a RecorderError.
     */
    async start(view) {
      if (this.busy) throw new RecorderError("busy", "A recording is already in progress.");
      this.view = view;
      this.cancelled = false;
      this._setState("requesting");

      if (!navigator.mediaDevices || !navigator.mediaDevices.getUserMedia) {
        this._reset();
        throw new RecorderError(
          "unavailable",
          "Recording needs a secure page. Open ECHON at http://127.0.0.1:5500 (not a file:// link) in a current browser.",
        );
      }
      if (!window.MediaRecorder) {
        this._reset();
        throw new RecorderError("unsupported", "This browser cannot record audio.");
      }

      try {
        this.stream = await navigator.mediaDevices.getUserMedia({
          audio: { echoCancellation: true, noiseSuppression: true, autoGainControl: true },
        });
      } catch (error) {
        this._reset();
        throw new RecorderError(
          error && error.name === "NotAllowedError" ? "permission_denied" : "microphone_error",
          permissionMessage(error),
        );
      }

      if (this.cancelled) {
        this._reset();
        throw new RecorderError("cancelled", "Recording discarded.");
      }
      const [mimeType, extension] = pickMime();
      try {
        this.mediaRecorder = mimeType
          ? new MediaRecorder(this.stream, { mimeType })
          : new MediaRecorder(this.stream);
      } catch (error) {
        this._reset();
        throw new RecorderError("unsupported", "This browser cannot record audio in a supported format.");
      }

      this.chunks = [];
      const recorder = this.mediaRecorder;
      const finished = new Promise((resolve, reject) => {
        recorder.ondataavailable = (event) => {
          if (event.data && event.data.size > 0) this.chunks.push(event.data);
        };
        recorder.onerror = (event) =>
          reject(new RecorderError("recorder_error", (event.error && event.error.message) || "Recording failed."));
        // The blob is built only after "stop" has delivered the final chunk;
        // the tracks are released afterwards, never before.
        recorder.onstop = () => {
          const durationMs = Date.now() - this.startedAt;
          const type = recorder.mimeType || mimeType || "audio/webm";
          const blob = new Blob(this.chunks, { type: type.split(";")[0] });
          const diagnostic = {
            source: this.view && this.view.source,
            mimeType: type,
            chunks: this.chunks.length,
            bytes: blob.size,
            durationMs,
            cancelled: this.cancelled,
          };
          console.debug("[echon-audio] recording stopped", diagnostic);
          this._releaseStream();
          if (this.cancelled) return reject(new RecorderError("cancelled", "Recording discarded."));
          if (durationMs < MIN_DURATION_MS || blob.size < MIN_BYTES) {
            return reject(new RecorderError(
              "too_short", "That was too short to hear anything. Hold on a moment longer and try again."));
          }
          resolve({ blob, extension, mimeType: type, durationMs, diagnostic });
        };
      });

      recorder.start(TIMESLICE_MS);
      this.startedAt = Date.now();
      console.debug("[echon-audio] recording started", { source: view.source, mimeType: recorder.mimeType });
      this._startMeter();
      this.timer = setInterval(() => {
        const elapsed = (Date.now() - this.startedAt) / 1000;
        this.view && this.view.onTick && this.view.onTick(elapsed, MAX_SECONDS);
        if (elapsed >= MAX_SECONDS) this.stop();
      }, 200);
      this._setState("recording");

      try {
        return await finished;
      } finally {
        this._stopMeter();
        clearInterval(this.timer);
        this.timer = null;
        this.mediaRecorder = null;
      }
    }

    stop() {
      if (this.mediaRecorder && this.mediaRecorder.state !== "inactive") this.mediaRecorder.stop();
    }

    cancel() {
      if (this.state === "requesting") {
        this.cancelled = true;
        return;
      }
      this.cancelled = true;
      this.stop();
    }

    /** Mark the active view as processing (upload + analysis in flight). */
    processing(view) {
      this.view = view;
      this._setState("processing");
    }

    done() {
      this._reset();
    }

    fail(view) {
      this.view = view;
      this._setState("error");
    }

    _releaseStream() {
      if (this.stream) this.stream.getTracks().forEach((track) => track.stop());
      this.stream = null;
    }

    _reset() {
      this._releaseStream();
      this._stopMeter();
      clearInterval(this.timer);
      this.timer = null;
      this.mediaRecorder = null;
      this._setState("idle");
    }

    _startMeter() {
      try {
        const Context = window.AudioContext || window.webkitAudioContext;
        this.audioContext = new Context();
        const source = this.audioContext.createMediaStreamSource(this.stream);
        this.analyser = this.audioContext.createAnalyser();
        this.analyser.fftSize = 512;
        source.connect(this.analyser);
      } catch (_) {
        return; // metering is cosmetic; recording continues without it
      }
      const samples = new Uint8Array(this.analyser.fftSize);
      const tick = () => {
        this.levelFrame = requestAnimationFrame(tick);
        this.analyser.getByteTimeDomainData(samples);
        let sum = 0;
        for (let i = 0; i < samples.length; i++) {
          const v = (samples[i] - 128) / 128;
          sum += v * v;
        }
        // Speech RMS sits around 0.02-0.2; map it to 0..1 with a soft curve.
        const level = Math.min(1, Math.sqrt(sum / samples.length) * 4.5);
        this.view && this.view.onLevel && this.view.onLevel(level);
      };
      tick();
    }

    _stopMeter() {
      if (this.levelFrame) cancelAnimationFrame(this.levelFrame);
      this.levelFrame = null;
      if (this.audioContext) this.audioContext.close().catch(() => {});
      this.audioContext = null;
      this.analyser = null;
      this.view && this.view.onLevel && this.view.onLevel(0);
    }
  }

  window.EchonRecorder = { VoiceRecorder, RecorderError, MAX_SECONDS };
})();
