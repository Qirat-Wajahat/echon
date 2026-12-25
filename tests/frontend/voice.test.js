// ECHON's voice player: the device's own voice takes over when the server is
// slow or silent, and an interrupted reply is dropped. Run: node --test tests/frontend/voice.test.js
const test = require("node:test");
const assert = require("node:assert");
const fs = require("node:fs");
const path = require("node:path");
const vm = require("node:vm");

const source = fs.readFileSync(path.join(__dirname, "../../frontend/js/voice.js"), "utf8")
  .replace(/FIRST_SENTENCE_MS = \d+/, "FIRST_SENTENCE_MS = 40")
  .replace(/LATER_SENTENCE_MS = \d+/, "LATER_SENTENCE_MS = 120");

function setUp({ reply, voices = [{ lang: "en-US", name: "Test" }] }) {
  const spoken = [], played = [];
  class Context {
    constructor() { this.state = "running"; this.destination = {}; }
    decodeAudioData(data) { return Promise.resolve(data); }
    createAnalyser() { return { fftSize: 0, connect() {}, getByteTimeDomainData() {} }; }
    createBufferSource() {
      return { connect() {}, stop() {}, start() { played.push(this.buffer); setTimeout(() => this.onended && this.onended(), 5); } };
    }
  }
  const speechSynthesis = {
    getVoices: () => voices, cancel() {},
    speak(u) { spoken.push(u.text); setTimeout(() => { u.onstart(); u.onend(); }, 1); },
  };
  const window = { AudioContext: Context, AbortController, speechSynthesis };
  const fetchStub = (url, options) => new Promise((resolve, reject) => {
    options.signal.addEventListener("abort", () => reject(new Error("aborted")));
    reply(JSON.parse(options.body).text, resolve);
  });
  const sandbox = {
    window, speechSynthesis, AbortController, fetch: fetchStub, setTimeout, clearTimeout, Uint8Array, Math, JSON, Promise, String,
    requestAnimationFrame: () => 0, cancelAnimationFrame() {},
    SpeechSynthesisUtterance: class { constructor(text) { this.text = text; } },
  };
  vm.runInNewContext(source, sandbox);
  const Voice = window.EchonVoice || sandbox.EchonVoice;
  return { voice: new Voice("/speak"), spoken, played };
}
const wav = (text) => ({ ok: true, status: 200, arrayBuffer: () => Promise.resolve(text) });

test("plays the server's voice sentence by sentence", async () => {
  const { voice, spoken, played } = setUp({ reply: (text, resolve) => resolve(wav(text)) });
  assert.equal(await voice.speak("That sounds really hard to carry. What happened after that, my friend?"), true);
  assert.equal(played.length, 2);
  assert.deepEqual(spoken, []);
});

test("a slow server hands over to the device's voice", async () => {
  const { voice, spoken, played } = setUp({ reply() {} });
  let started = 0;
  assert.equal(await voice.speak("I am glad you told me about it.", { onStart: () => { started += 1; } }), true);
  assert.deepEqual([played.length, spoken.length, started], [0, 1, 1]);
});

test("without a device voice for the language it waits longer for the server", async () => {
  const { voice, spoken, played } = setUp({ reply: (text, resolve) => setTimeout(() => resolve(wav(text)), 80) });
  assert.equal(await voice.speak("مجھے خوشی ہے کہ آپ نے بتایا۔", { language: "urdu" }), true);
  assert.deepEqual([played.length, spoken.length], [1, 0]);
});

test("stopping drops the reply silently", async () => {
  const { voice, spoken, played } = setUp({ reply() {} });
  const speaking = voice.speak("This one is interrupted before it starts.");
  voice.stop();
  assert.equal(await speaking, false);
  assert.deepEqual([played.length, spoken.length], [0, 0]);
});
