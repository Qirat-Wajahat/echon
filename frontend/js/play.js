/*
 * ECHON's playful corner: confetti, the expression mirror game, and a guided
 * breath. window.EchonPlay: party(emotion), initMirror(opts), initBreathe(opts)
 */
(function () {
  "use strict";

  const $ = (selector) => document.querySelector(selector);
  const reduced = () => window.matchMedia && matchMedia("(prefers-reduced-motion: reduce)").matches;
  const wait = (ms) => new Promise((resolve) => setTimeout(resolve, ms));

  // ---------- Confetti: little echoes (rings and dots), gone in two seconds ----------
  function party() {
    if (reduced()) return;
    const canvas = $("#party");
    const ctx = canvas.getContext("2d");
    const ratio = Math.min(2, devicePixelRatio || 1);
    canvas.width = innerWidth * ratio;
    canvas.height = innerHeight * ratio;
    const colours = ["#FFB81C", "#26C29A", "#FF7058", "#548FF0", "#9C7CFA"];
    const bits = Array.from({ length: 90 }, (_, i) => ({
      x: canvas.width * (i % 2 ? 0.12 : 0.88), y: canvas.height * 0.85,
      vx: (i % 2 ? 1 : -1) * (0.15 + Math.random() * 0.75) * canvas.width * 0.6,
      vy: -(0.7 + Math.random() * 0.75) * canvas.height, r: (4 + Math.random() * 9) * ratio,
      colour: colours[i % colours.length], ring: Math.random() < 0.5,
    }));
    let last = performance.now();
    const born = last;
    (function frame(now) {
      const dt = Math.min(0.04, (now - last) / 1000);
      last = now;
      const age = (now - born) / 1000;
      ctx.clearRect(0, 0, canvas.width, canvas.height);
      if (age > 2.4) return;
      ctx.globalAlpha = Math.min(1, (2.4 - age) * 1.6);
      bits.forEach((b) => {
        b.vy += canvas.height * 1.5 * dt; b.vx *= 1 - 1.4 * dt;
        b.x += b.vx * dt; b.y += b.vy * dt;
        ctx.beginPath(); ctx.arc(b.x, b.y, b.r, 0, Math.PI * 2);
        if (b.ring) { ctx.lineWidth = b.r * 0.45; ctx.strokeStyle = b.colour; ctx.stroke(); } else { ctx.fillStyle = b.colour; ctx.fill(); }
      });
      requestAnimationFrame(frame);
    })(last);
  }

  // ---------- Mirror game ----------
  const ROUNDS = [
    { emotion: "happy", prompt: "Give me your biggest smile", tip: "A real smile lifts the cheeks and crinkles the eyes. Lips alone look polite." },
    { emotion: "sad", prompt: "Now look a bit gloomy", tip: "Sadness pulls the inner eyebrows up and lets the corners of the mouth drop." },
    { emotion: "angry", prompt: "Your best grumpy face", tip: "Anger lowers the brows and tightens the lips. Concentration looks similar, so a scowl isn't proof of anger." },
    { emotion: "neutral", prompt: "And relax. No expression at all", tip: "Resting faces are often misread as cross or bored. Asking works better than guessing." },
  ];

  function initMirror({ ensureFace, placeFace, restoreFace, onWin }) {
    const modal = $("#mirrorModal");
    const start = $("#mirrorStart");
    let echo = null;
    let run = 0;
    let skip = () => {};

    async function play() {
      const mine = ++run;
      if (!(await ensureFace())) return;
      if (mine !== run || !modal.open) return;
      placeFace($("#mirrorFaceSlot"));
      modal.classList.add("playing");
      start.hidden = true;
      let matched = 0;
      for (const round of ROUNDS) {
        $("#mirrorPrompt").textContent = round.prompt;
        $("#mirrorTip").textContent = "";
        echo.setMood(round.emotion);
        echo.wear(round.emotion);
        document.documentElement.dataset.mood = round.emotion;
        const won = await holdExpression(round.emotion);
        if (mine !== run) return;
        if (won) { matched += 1; echo.hop(); }
        $("#mirrorPrompt").textContent = won ? "Got it!" : "Tricky one.";
        $("#mirrorTip").textContent = round.tip;
        await wait(3600);
        if (mine !== run) return;
      }
      echo.wear(null); echo.setMood("happy");
      document.documentElement.dataset.mood = "happy";
      $("#mirrorPrompt").textContent = `You matched ${matched} of ${ROUNDS.length}`;
      $("#mirrorTip").textContent = "Expressions are hints. The same face can mean different things in different people, so ECHON always weighs your words first.";
      $("#mirrorMeter").style.width = "0";
      modal.classList.remove("playing");
      start.textContent = "Play again"; start.hidden = false;
      if (matched >= 3) onWin();
    }

    /** Fill the meter while the expression is held; true when full, false on skip/timeout. */
    function holdExpression(emotion) {
      return new Promise((resolve) => {
        let charge = 0;
        const began = performance.now();
        const finish = (won) => { off(); skip = () => {}; resolve(won); };
        const off = window.EchonFace.subscribe((state) => {
          if (state.stopped) return finish(false);
          const score = state.face ? state.scores[emotion] : 0;
          charge = Math.max(0, Math.min(1, charge + (score - 0.33) * 0.2));
          $("#mirrorMeter").style.width = `${charge * 100}%`;
          if (charge >= 1) finish(true);
          else if (performance.now() - began > 14000) finish(false);
        });
        skip = () => finish(false);
      });
    }

    $("#mirrorSkip").addEventListener("click", () => skip());
    start.addEventListener("click", play);
    modal.addEventListener("close", () => {
      run += 1; skip();
      modal.classList.remove("playing");
      echo.wear(null);
      restoreFace();
    });
    document.querySelectorAll("[data-open-mirror]").forEach((button) => button.addEventListener("click", () => {
      if (!echo) echo = new window.EchoCharacter($("#mirrorEcho"));
      echo.setMood("neutral");
      $("#mirrorPrompt").textContent = "I pull a face, you copy it";
      $("#mirrorTip").textContent = "Needs your camera. The picture stays on this device.";
      $("#mirrorMeter").style.width = "0";
      start.textContent = "Start"; start.hidden = false;
      modal.showModal();
    }));
  }

  // ---------- Breathing: slow, with a longer out-breath (about 6 a minute) ----------
  function initBreathe({ onEnd }) {
    const modal = $("#breatheModal");
    const ring = $("#breatheRing");
    const word = $("#breatheWord");
    const start = $("#breatheStart");
    let echo = null;
    let run = 0;

    async function go() {
      const mine = ++run;
      start.hidden = true;
      for (let i = 0; i < 6; i++) {
        for (const [text, seconds, big] of [["Breathe in", 4, true], ["And slowly out", 6, false]]) {
          word.textContent = text;
          ring.style.setProperty("--d", `${seconds}s`);
          ring.parentElement.style.setProperty("--d", `${seconds}s`);
          ring.classList.toggle("big", big);
          await wait(seconds * 1000);
          if (mine !== run) return;
        }
      }
      word.textContent = "Nicely done";
      $("#breatheTip").textContent = "Notice your shoulders. If this helped, it works anywhere, even mid-exam.";
      start.textContent = "Another minute"; start.hidden = false;
      echo.hop();
    }
    start.addEventListener("click", go);
    modal.addEventListener("close", () => { run += 1; ring.classList.remove("big"); onEnd(); });
    document.addEventListener("click", (event) => {
      if (!event.target.closest("[data-open-breathe]")) return;
      if (!echo) { echo = new window.EchoCharacter($("#breatheEcho")); }
      echo.setMood("neutral");
      word.textContent = "Ready when you are";
      $("#breatheTip").textContent = "In for four, out for six. The longer breath out is what settles you.";
      start.textContent = "Start"; start.hidden = false;
      modal.showModal();
    });
  }

  window.EchonPlay = { party, initMirror, initBreathe };
})();
