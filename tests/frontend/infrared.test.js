// The infrared helper is only looked for on this computer's own copy of ECHON,
// or on a public site once its visitor has opened it with ?infrared=on.
const test = require("node:test");
const assert = require("node:assert/strict");

const saved = new Map();
let asked = 0;
global.window = {};
global.document = { baseURI: "http://localhost/" };
global.localStorage = { getItem: (key) => saved.get(key) ?? null, setItem: (key, value) => saved.set(key, value) };
global.fetch = async () => { asked += 1; return { json: async () => ({ infrared: true }) }; };
require("../../frontend/js/face.js");

async function look(hostname, search = "") {
  asked = 0;
  global.location = { hostname, search };
  return Boolean(await window.EchonFace._test.findInfrared()) && asked === 1;
}

test("a visitor to the public site is never searched for a helper", async () => {
  saved.clear();
  assert.equal(await look("echon.example"), false);
  assert.equal(asked, 0);
});

test("the link switches it on and off, and the choice is kept", async () => {
  saved.clear();
  assert.equal(await look("echon.example", "?infrared=on"), true);
  assert.equal(await look("echon.example"), true);
  assert.equal(await look("echon.example", "?infrared=off"), false);
  assert.equal(await look("echon.example"), false);
  assert.equal(asked, 0);
});

test("it is found by itself on this computer, and a strange value changes nothing", async () => {
  saved.clear();
  assert.equal(await look("localhost", "?infrared=maybe"), true);
  assert.equal(saved.size, 0);
});
