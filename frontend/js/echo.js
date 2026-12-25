/*
 * Echo: ECHON's living character, drawn on a canvas.
 *
 * One soft creature whose outline is the voice itself: it ripples with the
 * user's microphone level while listening and its mouth moves with ECHON's own
 * voice while speaking. Colour follows the mood of the conversation; the face
 * shows an *empathic* reaction, not a copy - when someone is angry or scared,
 * Echo looks steady and attentive rather than angry or scared back.
 *
 * window.EchoCharacter: new EchoCharacter(canvas), then
 *   setMood(emotion, feeling)  setState("idle"|"listening"|"thinking"|"speaking"|"sleeping")
 *   setLevel(0..1)    wear(emotion|null)  act out an emotion (mirror game)
 *   poke()            hop()  nod()
 */
(function () {
  "use strict";

  const TAU = Math.PI * 2;
  const REDUCED = window.matchMedia ? matchMedia("(prefers-reduced-motion: reduce)") : { matches: false };

  // [light, main, deep] body colours per emotion.
  const COLOURS = {
    neutral: [[134, 239, 205], [38, 194, 154], [10, 133, 112]],
    caring: [[134, 239, 205], [38, 194, 154], [10, 133, 112]],
    happy: [[255, 226, 122], [255, 184, 28], [232, 128, 8]],
    sad: [[160, 200, 255], [84, 143, 240], [44, 88, 190]],
    angry: [[255, 178, 158], [255, 112, 88], [208, 58, 52]],
    fearful: [[212, 194, 255], [156, 124, 250], [102, 72, 204]],
    disgust: [[206, 232, 130], [138, 186, 66], [82, 132, 38]],
  };

  // mouth: -1 frown .. 1 smile; open 0..1; eye 0..1.4; brow = visibility,
  // tilt > 0 worried (inner ends up), < 0 angry; blush 0..1; lid squints.
  const FACES = {
    idle: { mouth: 0.45, open: 0, eye: 1, brow: 0, tilt: 0, blush: 0.25, lift: 0 },
    joy: { mouth: 1, open: 0.55, eye: 0.72, brow: 0, tilt: 0, blush: 1, lift: 0 },
    tender: { mouth: 0.14, open: 0, eye: 0.94, brow: 0.8, tilt: 0.55, blush: 0.35, lift: 0 },
    steady: { mouth: 0.05, open: 0, eye: 0.98, brow: 0.7, tilt: 0.16, blush: 0.15, lift: 0 },
    reassure: { mouth: 0.38, open: 0, eye: 1.02, brow: 0.7, tilt: 0.42, blush: 0.4, lift: 0 },
    wry: { mouth: -0.08, open: 0, eye: 0.7, brow: 0.7, tilt: -0.05, blush: 0.1, lift: 0.5 },
    caring: { mouth: -0.04, open: 0, eye: 1, brow: 0.85, tilt: 0.6, blush: 0.2, lift: 0 },
    wow: { mouth: 0.1, open: 0.5, eye: 1.32, brow: 0.8, tilt: 0.1, blush: 0.4, lift: 0.9 },
    wonder: { mouth: 0.18, open: 0, eye: 1.12, brow: 0.7, tilt: 0.12, blush: 0.3, lift: 0.7 },
    listening: { mouth: 0.25, open: 0, eye: 1.16, brow: 0.35, tilt: 0.1, blush: 0.3, lift: 0.3 },
    thinking: { mouth: 0.02, open: 0, eye: 0.9, brow: 0.55, tilt: 0.1, blush: 0.2, lift: 0.6 },
    sleeping: { mouth: 0.2, open: 0.12, eye: 0.03, brow: 0, tilt: 0, blush: 0.4, lift: 0 },
    // Acted emotions, used only by the mirror game.
    act_happy: { mouth: 1, open: 0.7, eye: 0.6, brow: 0, tilt: 0, blush: 1, lift: 0 },
    act_sad: { mouth: -0.8, open: 0, eye: 0.8, brow: 1, tilt: 0.95, blush: 0, lift: 0 },
    act_angry: { mouth: -0.6, open: 0.12, eye: 0.72, brow: 1, tilt: -0.95, blush: 0, lift: 0 },
    act_fearful: { mouth: -0.35, open: 0.5, eye: 1.4, brow: 1, tilt: 0.7, blush: 0, lift: 0.6 },
    act_disgust: { mouth: -0.7, open: 0.1, eye: 0.42, brow: 1, tilt: -0.45, blush: 0, lift: 0 },
    act_neutral: { mouth: 0, open: 0, eye: 0.95, brow: 0.3, tilt: 0, blush: 0, lift: 0 },
  };
  const EMPATHY = { neutral: "idle", caring: "caring", happy: "joy", sad: "tender", angry: "steady", fearful: "reassure", disgust: "wry" };
  // Finer feelings (ml/feelings.py) that deserve their own look.
  const FEELING_FACES = {
    surprised: "wow", curious: "wonder", confused: "wonder", bored: "wry", hopeful: "reassure", lonely: "tender",
    grieving: "caring", hurt: "tender", guilty: "tender", embarrassed: "reassure", nervous: "reassure", stressed: "reassure",
  };
  const FACE_KEYS = Object.keys(FACES.idle);

  const lerp = (a, b, t) => a + (b - a) * t;
  const rgb = (c, a = 1) => `rgba(${c[0] | 0},${c[1] | 0},${c[2] | 0},${a})`;

  class EchoCharacter {
    constructor(canvas) {
      this.canvas = canvas;
      this.ctx = canvas.getContext("2d");
      this.mood = "neutral";
      this.state = "idle";
      this.acting = null;
      this.level = 0;
      this.targetLevel = 0;
      this.colour = COLOURS.neutral.map((c) => [...c]);
      this.face = { ...FACES.idle };
      this.gaze = { x: 0, y: 0, tx: 0, ty: 0 };
      this.squash = { v: 0, p: 0 };   // spring: >0 flat, <0 tall
      this.jump = { v: 0, p: 0 };
      this.lean = { v: 0, p: 0 };
      this.rings = [];
      this.blinkAt = 1.5;
      this.blink = 0;
      this.glanceAt = 4;
      this.giggle = 0;
      this.time = 0;
      this.lastRing = 0;
      this.visible = true;
      this._tick = this._tick.bind(this);
      this._onPointer = (event) => {
        const box = canvas.getBoundingClientRect();
        if (!box.width) return;
        const dx = event.clientX - (box.left + box.width / 2);
        const dy = event.clientY - (box.top + box.height / 2);
        const far = Math.hypot(dx, dy) || 1;
        const pull = Math.min(1, far / 260);
        this.gaze.tx = (dx / far) * pull;
        this.gaze.ty = (dy / far) * pull;
        this.pointerAt = this.time;
      };
      window.addEventListener("pointermove", this._onPointer, { passive: true });
      if ("IntersectionObserver" in window) {
        new IntersectionObserver((entries) => {
          this.visible = entries[entries.length - 1].isIntersecting;
          if (this.visible) this._start();
        }).observe(canvas);
      }
      document.addEventListener("visibilitychange", () => { if (!document.hidden) this._start(); });
      this._start();
    }

    setMood(emotion, feeling) {
      this.mood = COLOURS[emotion] ? emotion : "neutral";
      this.feeling = FEELING_FACES[feeling] || null;
      this._start();
    }
    setState(state) {
      if (state === this.state) return;
      if (state === "listening") this.squash.v -= 2.2;
      if (this.state === "sleeping") this.jump.v -= 2;
      this.state = state;
      this._start();
    }
    setLevel(level) { this.targetLevel = Math.max(0, Math.min(1, level || 0)); }
    wear(emotion) { this.acting = emotion && COLOURS[emotion] ? emotion : null; this.squash.v += 2; this._start(); }
    poke() { this.squash.v += 5.5; this.lean.v += (Math.random() - 0.5) * 7; this.giggle = 1.1; this._start(); }
    hop() { this.jump.v -= 5.2; this.squash.v += 2; this._start(); }
    nod() { this.jump.v += 2.4; this._start(); }

    _start() {
      if (this.frame || !this.visible || document.hidden) return;
      this.last = performance.now();
      this.frame = requestAnimationFrame(this._tick);
    }

    _tick(now) {
      this.frame = null;
      const dt = Math.min(0.05, (now - this.last) / 1000);
      this.last = now;
      this.time += dt;
      this._step(dt);
      this._draw();
      if (this.visible && !document.hidden) this.frame = requestAnimationFrame(this._tick);
    }

    _spring(s, dt, stiffness, damping) {
      s.v += (-stiffness * s.p - damping * s.v) * dt;
      s.p += s.v * dt;
    }

    _targetFace() {
      if (this.acting) return FACES[`act_${this.acting}`];
      if (this.giggle > 0) return FACES.joy;
      if (this.state === "listening" || this.state === "thinking" || this.state === "sleeping") return FACES[this.state];
      return FACES[this.feeling || EMPATHY[this.mood]];
    }

    _step(dt) {
      const ease = 1 - Math.exp(-dt * 7);
      const palette = COLOURS[this.acting || this.mood];
      this.colour.forEach((c, i) => c.forEach((_, j) => { c[j] = lerp(c[j], palette[i][j], 1 - Math.exp(-dt * 2.6)); }));
      const face = this._targetFace();
      FACE_KEYS.forEach((key) => { this.face[key] = lerp(this.face[key], face[key], ease); });
      this.level = lerp(this.level, this.targetLevel, 1 - Math.exp(-dt * (this.targetLevel > this.level ? 26 : 9)));
      this.giggle = Math.max(0, this.giggle - dt);
      this._spring(this.squash, dt, 130, 8);
      this._spring(this.jump, dt, 95, 9);
      this._spring(this.lean, dt, 80, 6);

      this.blinkAt -= dt;
      if (this.blinkAt <= 0) { this.blink = 1; this.blinkAt = Math.random() < 0.18 ? 0.24 : 2 + Math.random() * 3.6; }
      this.blink = Math.max(0, this.blink - dt * 6.5);

      if (this.state === "thinking") {
        this.gaze.tx = Math.sin(this.time * 1.5) * 0.65;
        this.gaze.ty = -0.65;
      } else if (this.state === "listening" || this.state === "speaking") {
        this.gaze.tx *= 0.92; this.gaze.ty *= 0.92;   // eye contact
      } else if (!this.pointerAt || this.time - this.pointerAt > 3) {
        this.glanceAt -= dt;
        if (this.glanceAt <= 0) {
          const away = Math.random() < 0.6;
          this.gaze.tx = away ? (Math.random() - 0.5) * 1.3 : 0;
          this.gaze.ty = away ? (Math.random() - 0.5) * 0.7 : 0;
          this.glanceAt = 1.2 + Math.random() * 3;
        }
      }
      this.gaze.x = lerp(this.gaze.x, this.gaze.tx, 1 - Math.exp(-dt * 9));
      this.gaze.y = lerp(this.gaze.y, this.gaze.ty, 1 - Math.exp(-dt * 9));

      const active = this.state === "listening" || this.state === "speaking";
      if (active && this.time - this.lastRing > 0.34 && this.level > 0.1 && !REDUCED.matches) {
        this.rings.push({ age: 0, power: this.level });
        this.lastRing = this.time;
      }
      this.rings = this.rings.filter((ring) => (ring.age += dt) < 1.7);
    }

    _draw() {
      const { canvas, ctx } = this;
      const box = canvas.getBoundingClientRect();
      const ratio = Math.min(2, window.devicePixelRatio || 1);
      const width = Math.round(box.width * ratio);
      const height = Math.round(box.height * ratio);
      if (!width || !height) return;
      if (canvas.width !== width || canvas.height !== height) { canvas.width = width; canvas.height = height; }
      ctx.clearRect(0, 0, width, height);

      const still = REDUCED.matches;
      const t = still ? 0 : this.time;
      const size = Math.min(width, height);
      const R = size * 0.29;
      const breathe = still ? 0 : Math.sin(t * (this.state === "sleeping" ? 1.2 : 1.9)) * (this.state === "sleeping" ? 0.035 : 0.018);
      const giggle = this.giggle > 0 && !still ? Math.sin(t * 38) * 0.018 * this.giggle : 0;
      const cx = width / 2 + giggle * size;
      const cy = height * 0.5 + this.jump.p * size * 0.09 + (still ? 0 : Math.sin(t * 1.3) * size * 0.008);
      const sx = 1 + this.squash.p * 0.32 - breathe * 0.6;
      const sy = 1 - this.squash.p * 0.32 + breathe;
      const [light, main, deep] = this.colour;

      // Echo rings travelling outwards from the voice.
      this.rings.forEach((ring) => {
        const k = ring.age / 1.7;
        ctx.beginPath();
        ctx.arc(cx, cy, R * (1.08 + k * 0.62), 0, TAU);
        ctx.strokeStyle = rgb(main, (1 - k) * 0.5 * ring.power);
        ctx.lineWidth = size * 0.012 * (1 - k * 0.6);
        ctx.stroke();
      });

      // Ground shadow shrinks as Echo jumps.
      ctx.save();
      ctx.translate(width / 2, height * 0.5 + R * 1.27);
      ctx.scale(1, 0.13);
      const ground = ctx.createRadialGradient(0, 0, 0, 0, 0, R * 0.95);
      ground.addColorStop(0, rgb(deep, 0.34));
      ground.addColorStop(1, rgb(deep, 0));
      ctx.fillStyle = ground;
      ctx.beginPath(); ctx.arc(0, 0, R * (0.95 + this.jump.p * 0.16), 0, TAU); ctx.fill();
      ctx.restore();

      ctx.save();
      ctx.translate(cx, cy);
      ctx.rotate(this.lean.p * 0.09 + (still ? 0 : Math.sin(t * 0.9) * 0.02) + (this.state === "listening" ? 0.07 : 0));
      ctx.scale(sx, sy);

      // Body: a circle whose edge is the voice.
      const points = 72;
      // Fine ripples turn into jagged teeth when Echo is tiny, so they shrink too.
      const wave = this.level * (this.state === "listening" ? 0.13 : 0.06) * Math.min(1, R / 60);
      const outline = [];
      for (let i = 0; i < points; i++) {
        const a = (i / points) * TAU;
        const soft = Math.sin(a * 3 + t * 0.9) * 0.014 + Math.sin(a * 2 - t * 0.7) * 0.02;
        const voice = wave * (Math.sin(a * 9 + t * 9) * 0.6 + Math.sin(a * 14 - t * 13) * 0.4);
        const r = R * (1 + soft + voice + (Math.sin(a) > 0 ? 0.03 * Math.sin(a) : 0));
        outline.push([Math.cos(a) * r, Math.sin(a) * r]);
      }
      ctx.beginPath();
      outline.forEach(([x, y], i) => {
        const [nx, ny] = outline[(i + 1) % points];
        if (!i) { const [px, py] = outline[points - 1]; ctx.moveTo((px + x) / 2, (py + y) / 2); }
        ctx.quadraticCurveTo(x, y, (x + nx) / 2, (y + ny) / 2);
      });
      ctx.closePath();
      const body = ctx.createRadialGradient(-R * 0.35, -R * 0.45, R * 0.1, 0, R * 0.1, R * 1.25);
      body.addColorStop(0, rgb(light)); body.addColorStop(0.52, rgb(main)); body.addColorStop(1, rgb(deep));
      ctx.fillStyle = body;
      ctx.fill();
      ctx.save(); ctx.clip();
      ctx.beginPath(); ctx.ellipse(-R * 0.36, -R * 0.62, R * 0.36, R * 0.17, -0.5, 0, TAU);
      ctx.fillStyle = "rgba(255,255,255,.34)"; ctx.fill();
      ctx.restore();

      this._drawFace(R, t);
      ctx.restore();
      if (this.state === "sleeping" && !still) this._drawSnore(cx, cy, R, t);
    }

    _drawFace(R, t) {
      const { ctx, face } = this;
      const ink = "#142420";
      const gx = this.gaze.x * R * 0.13;
      const gy = this.gaze.y * R * 0.09;
      const eyeX = R * 0.33;
      const eyeY = -R * 0.08 + gy;
      const open = Math.max(0.04, face.eye * (1 - Math.sin(Math.min(1, this.blink) * Math.PI)));

      if (face.blush > 0.02) {
        ctx.fillStyle = `rgba(255,96,96,${0.26 * face.blush})`;
        [-1, 1].forEach((side) => {
          ctx.beginPath(); ctx.ellipse(side * R * 0.56 + gx, R * 0.16 + gy, R * 0.14, R * 0.085, 0, 0, TAU); ctx.fill();
        });
      }
      ctx.lineCap = "round"; ctx.lineJoin = "round";
      [-1, 1].forEach((side) => {
        const x = side * eyeX + gx;
        const w = R * 0.115;
        const h = R * 0.2 * open;
        ctx.fillStyle = ink; ctx.strokeStyle = ink;
        if (open < 0.16) {
          ctx.lineWidth = R * 0.055;
          ctx.beginPath(); ctx.moveTo(x - w, eyeY); ctx.quadraticCurveTo(x, eyeY + R * 0.06, x + w, eyeY); ctx.stroke();
        } else if (face.mouth > 0.85 && open < 0.85) {
          // Smiling eyes: cheeks push the lids up (what makes a smile look real).
          ctx.lineWidth = R * 0.068;
          ctx.beginPath(); ctx.moveTo(x - w * 1.05, eyeY + R * 0.05); ctx.quadraticCurveTo(x, eyeY - R * 0.15, x + w * 1.05, eyeY + R * 0.05); ctx.stroke();
        } else {
          ctx.beginPath(); ctx.ellipse(x, eyeY, w, h, 0, 0, TAU); ctx.fill();
          ctx.fillStyle = "rgba(255,255,255,.95)";
          ctx.beginPath(); ctx.arc(x + w * 0.32 + gx * 0.15, eyeY - h * 0.36, w * 0.34, 0, TAU); ctx.fill();
        }
        if (face.brow > 0.05) {
          const by = eyeY - R * 0.31 - face.lift * R * 0.07;
          const inner = -face.tilt * R * 0.11;
          ctx.globalAlpha = Math.min(1, face.brow);
          ctx.strokeStyle = ink; ctx.lineWidth = R * 0.05;
          ctx.beginPath();
          ctx.moveTo(x - side * R * 0.13, by + inner);
          ctx.quadraticCurveTo(x, by - R * 0.03, x + side * R * 0.13, by - inner * 0.6);
          ctx.stroke();
          ctx.globalAlpha = 1;
        }
      });

      // Mouth: opens with ECHON's voice while speaking.
      const talk = this.state === "speaking" ? Math.min(1, this.level * 1.25) : 0;
      const opening = Math.max(face.open, talk * 0.75);
      const mw = R * (0.2 + Math.max(0, face.mouth) * 0.09 - talk * 0.05);
      const my = R * 0.26 + gy;
      const curve = face.mouth * R * 0.17;
      ctx.strokeStyle = ink; ctx.lineWidth = R * 0.055;
      if (opening < 0.06) {
        ctx.beginPath(); ctx.moveTo(gx - mw, my - curve * 0.3); ctx.quadraticCurveTo(gx, my + curve, gx + mw, my - curve * 0.3); ctx.stroke();
      } else {
        const depth = R * 0.3 * opening;
        const top = my - curve * 0.35;
        ctx.beginPath();
        ctx.moveTo(gx - mw, top);
        ctx.quadraticCurveTo(gx, top + (face.mouth >= 0 ? curve * 0.35 : curve * 1.4), gx + mw, top);
        ctx.quadraticCurveTo(gx + mw * 0.85, top + depth * 1.35, gx, top + depth * 1.35);
        ctx.quadraticCurveTo(gx - mw * 0.85, top + depth * 1.35, gx - mw, top);
        ctx.closePath();
        ctx.fillStyle = "#5b1f2b"; ctx.fill();
        ctx.save(); ctx.clip();
        ctx.fillStyle = "#ff8d90";
        ctx.beginPath(); ctx.ellipse(gx, top + depth * 1.35, mw * 0.62, depth * 0.55, 0, 0, TAU); ctx.fill();
        ctx.restore(); ctx.stroke();
      }
    }

    _drawSnore(cx, cy, R, t) {
      const { ctx } = this;
      for (let i = 0; i < 3; i++) {
        const k = (t * 0.32 + i / 3) % 1;
        ctx.globalAlpha = Math.sin(k * Math.PI) * 0.75;
        ctx.fillStyle = rgb(this.colour[2]);
        ctx.font = `700 ${R * (0.16 + k * 0.2)}px "Bricolage Grotesque", sans-serif`;
        ctx.fillText("z", cx + R * (0.62 + k * 0.45 + Math.sin(k * 7) * 0.06), cy - R * (0.6 + k * 0.7));
      }
      ctx.globalAlpha = 1;
    }
  }

  window.EchoCharacter = EchoCharacter;
})();
