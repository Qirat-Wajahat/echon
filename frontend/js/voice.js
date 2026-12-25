/*
 * ECHON's speaking voice.
 *
 * Replies are spoken with ECHON's own voice from the server (POST /speak); if
 * that is unavailable or too slow the browser's voice is used, so ECHON is never
 * mute by accident. While audio plays, onLevel(0..1) drives Echo's mouth.
 */
(function () {
  "use strict";

  const FIRST_SENTENCE_MS = 9000;
  const LATER_SENTENCE_MS = 25000;
  const URDU = /[\u0600-\u06ff]/;

  class EchonVoice {
    constructor(url) {
      this.url = url;
      this.token = 0;
      this.context = null;
      this.serverDown = false;
    }

    /** Browsers only allow sound after a tap; call this from any click. */
    unlock() {
      const Context = window.AudioContext || window.webkitAudioContext;
      if (!Context) return;
      if (!this.context) this.context = new Context();
      if (this.context.state === "suspended") this.context.resume().catch(() => {});
    }

    stop() {
      this.token += 1;
      if (this.requests) this.requests.abort();  // sentences nobody will hear
      this.requests = null;
      if (this.source) { try { this.source.stop(); } catch (_) { /* already ended */ } }
      this.source = null;
      if (window.speechSynthesis) speechSynthesis.cancel();
      if (this.finish) this.finish(false);
    }

    /** Speak `text`; resolves true when finished, false when interrupted or silent. */
    async speak(text, { language = "english", mood = "neutral", onStart, onLevel } = {}) {
      this.stop();
      const token = this.token;
      this.unlock();
      this.requests = window.AbortController ? new AbortController() : null;
      const parts = splitSentences(text);
      // A reply that is spoken too late feels broken, so a slow server hands
      // over to the device's own voice (when it has one for this language).
      let next = this._fetch(parts[0], language, mood, deviceVoice(text) ? FIRST_SENTENCE_MS : LATER_SENTENCE_MS);
      let started = false;
      for (let i = 0; i < parts.length; i++) {
        const buffer = await next;
        if (token !== this.token) return false;
        if (!buffer) {
          return this._browserVoice(parts.slice(i).join(" "), language, token, () => {
            if (!started && onStart) onStart();
          }, onLevel);
        }
        // The following sentence is prepared while this one plays.
        next = i + 1 < parts.length ? this._fetch(parts[i + 1], language, mood, LATER_SENTENCE_MS) : null;
        if (!started) { started = true; if (onStart) onStart(); }
        if (!(await this._play(buffer, token, onLevel))) return false;
      }
      return true;
    }

    async _fetch(text, language, mood, limit) {
      if (this.serverDown || !this.context) return null;
      const requests = this.requests;
      const timer = setTimeout(() => { if (requests) requests.abort(); }, limit);
      try {
        const response = await fetch(this.url, {
          method: "POST", headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ text, language, mood }),
          signal: requests ? requests.signal : undefined,
        });
        if (response.status === 503) this.serverDown = true;
        if (!response.ok) return null;
        return await this.context.decodeAudioData(await response.arrayBuffer());
      } catch (_) { return null; } finally { clearTimeout(timer); }
    }

    _play(buffer, token, onLevel) {
      return new Promise((resolve) => {
        const analyser = this.context.createAnalyser();
        analyser.fftSize = 512;
        const source = this.context.createBufferSource();
        source.buffer = buffer;
        source.connect(analyser); analyser.connect(this.context.destination);
        const samples = new Uint8Array(analyser.fftSize);
        let frame;
        const meter = () => {
          analyser.getByteTimeDomainData(samples);
          let sum = 0;
          for (const s of samples) sum += ((s - 128) / 128) ** 2;
          if (onLevel) onLevel(Math.min(1, Math.sqrt(sum / samples.length) * 5));
          frame = requestAnimationFrame(meter);
        };
        const done = (finished) => {
          cancelAnimationFrame(frame);
          this.finish = null;
          if (onLevel) onLevel(0);
          resolve(finished && token === this.token);
        };
        this.finish = done;
        source.onended = () => done(true);
        this.source = source;
        source.start();
        meter();
      });
    }

    _browserVoice(text, language, token, onStart, onLevel) {
      return new Promise((resolve) => {
        if (!window.speechSynthesis) return resolve(false);
        const urdu = URDU.test(text);
        const voice = deviceVoice(text);
        if (urdu && !voice) return resolve(false);
        const utterance = new SpeechSynthesisUtterance(text);
        utterance.voice = voice;
        utterance.lang = utterance.voice ? utterance.voice.lang : urdu ? "ur-PK" : "en-US";
        let frame, phase = 0;
        const wobble = () => {
          phase += 0.22;
          if (onLevel) onLevel(0.3 + 0.3 * Math.abs(Math.sin(phase)) * (0.6 + 0.4 * Math.sin(phase * 0.37)));
          frame = requestAnimationFrame(wobble);
        };
        const done = (finished) => {
          cancelAnimationFrame(frame);
          this.finish = null;
          if (onLevel) onLevel(0);
          resolve(finished && token === this.token);
        };
        this.finish = done;
        utterance.onstart = () => { onStart(); wobble(); };
        utterance.onend = () => done(true);
        utterance.onerror = () => done(false);
        speechSynthesis.speak(utterance);
      });
    }
  }

  /** The device's best voice for the text's script, or null. */
  function deviceVoice(text) {
    if (!window.speechSynthesis) return null;
    const wanted = URDU.test(text) ? /^ur/i : /^en/i;
    const matches = speechSynthesis.getVoices().filter((v) => wanted.test(v.lang));
    return matches.find((v) => /natural|online|google/i.test(v.name)) || matches[0] || null;
  }

  /** Short pieces start sooner; very short ones are joined to sound natural. */
  function splitSentences(text) {
    const pieces = String(text).match(/[^.!?۔؟\n]+[.!?۔؟]*\s*/g) || [String(text)];
    const out = [];
    pieces.forEach((piece) => {
      const clean = piece.trim();
      if (!clean) return;
      if (out.length && (out[out.length - 1].length < 28 || clean.length < 12)) out[out.length - 1] += ` ${clean}`;
      else out.push(clean);
    });
    return out.length ? out : [String(text)];
  }

  window.EchonVoice = EchonVoice;
  window.EchonVoice.splitSentences = splitSentences;
})();
