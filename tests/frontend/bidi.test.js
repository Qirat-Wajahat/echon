// Tests for frontend/js/bidi.js (run: node --test tests/frontend/).
const test = require("node:test");
const assert = require("node:assert/strict");
const path = require("node:path");
const bidi = require(path.join(__dirname, "..", "..", "frontend", "js", "bidi.js"));

const join = (lines) => lines.map((l) => l.segments.map((s) => s.text).join("")).join("\n");
const runs = (line) => line.segments.filter((s) => s.dir).map((s) => [s.dir, s.text]);

const CASES = [
  "Right now میں اپنے room میں بیٹھا ہوں۔",
  "میں نے laptop پر assignment submit کر دی ہے؟",
  "Honestly، مجھے سمجھ نہیں آ رہا کہ کیا کروں۔",
  "میرا interview کل صبح 10 بجے ہے، room 3B میں۔",
  "یار, I can't believe it! واقعی",
  "Is it okay? ہاں ٹھیک ہے\n\nSecond paragraph، دوسرا\nآخری لائن with English",
  "1234 5678",
  "",
];

test("text is never changed, reordered or reversed", () => {
  for (const text of CASES) assert.equal(join(bidi.segment(text)), text);
});

test("English-first lines are LTR and Urdu-first lines are RTL", () => {
  assert.equal(bidi.lineDirection("Right now میں room میں ہوں"), "ltr");
  assert.equal(bidi.lineDirection("میں نے laptop پر کام کیا"), "rtl");
  assert.equal(bidi.lineDirection("123 ، !"), null);
});

test("English followed by Urdu: the Urdu run is isolated", () => {
  const [line] = bidi.segment("I went home اور سو گیا");
  assert.equal(line.dir, "ltr");
  assert.deepEqual(runs(line), [["rtl", "اور سو گیا"]]);
});

test("Urdu followed by English: the English run is isolated", () => {
  const [line] = bidi.segment("آج میں نے دیکھا a new movie");
  assert.equal(line.dir, "rtl");
  assert.deepEqual(runs(line), [["ltr", "a new movie"]]);
});

test("multiple switches keep logical order and inner spaces/digits", () => {
  const [line] = bidi.segment("میرا interview کل صبح 10 بجے ہے، room 3B میں۔");
  assert.deepEqual(runs(line), [["ltr", "interview"], ["ltr", "room 3B"]]);
});

test("punctuation after a run stays with it mid-line, with the line at the end", () => {
  let [line] = bidi.segment("یار, I can't believe it! واقعی");
  assert.deepEqual(runs(line), [["ltr", "I can't believe it!"]]);
  [line] = bidi.segment("کیا تم نے laptop?");
  assert.deepEqual(runs(line), [["ltr", "laptop"]]);
  assert.equal(line.segments.at(-1).text, "?");
});

test("Urdu punctuation and English question marks", () => {
  const [line] = bidi.segment("Is it okay? ہاں، ٹھیک ہے؟");
  assert.equal(line.dir, "ltr");
  assert.deepEqual(runs(line), [["rtl", "ہاں، ٹھیک ہے؟"]]);
});

test("lines and paragraphs each get their own direction", () => {
  const lines = bidi.segment("Is it okay? ہاں ٹھیک ہے\n\nSecond paragraph، دوسرا\nآخری لائن with English");
  assert.deepEqual(lines.map((l) => l.dir), ["ltr", null, "ltr", "rtl"]);
  assert.deepEqual(runs(lines[3]), [["ltr", "with English"]]);
});

test("HTML output escapes text and marks runs", () => {
  const html = bidi.toHtml("<b>hi</b> اور & سلام");
  assert.match(html, /^<span class="bidi-line" dir="ltr">&lt;b&gt;hi&lt;\/b&gt; <bdi dir="rtl">اور &amp; سلام<\/bdi><\/span>$/);
  assert.equal(bidi.toHtml("a\n\nb").split('class="bidi-line"').length - 1, 3);
});

test("numbers next to English words stay with them inside Urdu lines", () => {
  let [line] = bidi.segment("آخری لائن with English words اور numbers 2026");
  assert.deepEqual(runs(line), [["ltr", "with English words"], ["ltr", "numbers 2026"]]);
  [line] = bidi.segment("مجھے 10 minutes لگیں گے");
  assert.deepEqual(runs(line), [["ltr", "10 minutes"]]);
  [line] = bidi.segment("میں نے iPhone 15 لیا۔");
  assert.deepEqual(runs(line), [["ltr", "iPhone 15"]]);
  // A number with Urdu on both sides is not pulled into an English run.
  [line] = bidi.segment("میرا interview کل صبح 10 بجے ہے");
  assert.deepEqual(runs(line), [["ltr", "interview"]]);
  [line] = bidi.segment("یہ 2026. میں ہوا");
  assert.deepEqual(runs(line), []);
});
