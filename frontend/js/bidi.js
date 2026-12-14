/* Mixed English–Urdu message rendering.
 *
 * The text itself is never changed, reordered or reversed: this only adds
 * direction markup around it so the browser's bidi algorithm lays it out
 * correctly.
 *
 *  - Each line (paragraph) gets its own direction from its first strong
 *    letter: Urdu-first lines are right-to-left, English-first lines are
 *    left-to-right, and each line aligns to its own start.
 *  - Inside a line, a run of the opposite direction (English words in an Urdu
 *    sentence, Urdu words in an English sentence) is wrapped in
 *    <bdi dir="ltr|rtl">, so its internal spaces, digits and apostrophes stay
 *    with it and neutral characters around it do not jump to the wrong side.
 *  - Punctuation right after a run ("I can't believe it!" inside Urdu)
 *    belongs to that run when more text of the line's own direction follows;
 *    at the end of a line it belongs to the line (an Urdu sentence ending in
 *    an English word still ends on the left).
 *
 * Exposed as window.EchonBidi in the browser and module.exports in Node (for
 * the tests in tests/frontend/bidi.test.js).
 */
(function (root) {
  "use strict";

  // Strong right-to-left letters: Hebrew, Arabic (incl. Urdu letters, \u06D4 and \u061F),
  // Syriac, Thaana, NKo, Arabic presentation forms. Left out because they are
  // neutral or weak in the Unicode bidi algorithm: the Arabic comma (\u060C),
  // Arabic-Indic and Urdu digits, and combining vowel marks.
  const RTL = "\u0590-\u05FF\u0608\u060B\u060D-\u064A\u066D-\u066F\u0671-\u06D5\u06E5\u06E6"
    + "\u06EE\u06EF\u06FA-\u08FF\uFB1D-\uFDFF\uFE70-\uFEFF";
  // Latin letters (basic and accented).
  const LTR = "A-Za-z\u00C0-\u024F\u1E00-\u1EFF";
  const FIRST_STRONG = new RegExp(`[${RTL}${LTR}]`);
  const RTL_CHAR = new RegExp(`[${RTL}]`);
  // From the first to the last opposite-direction letter, never crossing a
  // letter of the line's own direction.
  // In an Urdu line, numbers written right next to English words belong to
  // them ("iPhone 15", "10 minutes"); other numbers stay where they are.
  const NUM = "[0-9]+(?:[.,:/-][0-9]+)*";
  const LTR_RUN = new RegExp(`(?:${NUM}[ \\t]+)*[${LTR}](?:[^${RTL}\\n]*[${LTR}])?(?:[ \\t]+${NUM})*`, "g");
  const RTL_RUN = new RegExp(`[${RTL}](?:[^${LTR}\\n]*[${RTL}])?`, "g");
  const CLOSING = /^[!?.,:;)\]}'"\u2019\u201D\u2026]+/;
  const OPENING = /[(\[{'"\u2018\u201C]+$/;

  function escapeHtml(text) {
    return String(text)
      .replace(/&/g, "&amp;").replace(/</g, "&lt;").replace(/>/g, "&gt;")
      .replace(/"/g, "&quot;").replace(/'/g, "&#39;");
  }

  function lineDirection(line) {
    const first = line.match(FIRST_STRONG);
    if (!first) return null;
    return RTL_CHAR.test(first[0]) ? "rtl" : "ltr";
  }

  /* [{text, dir}] for one line: dir is null for text in the line's own
   * direction and "ltr"/"rtl" for an isolated opposite run. Joining every
   * text gives back the line exactly. */
  function segmentLine(line) {
    const base = lineDirection(line);
    if (!base) return { dir: null, segments: [{ text: line, dir: null }] };
    const runDir = base === "rtl" ? "ltr" : "rtl";
    const pattern = base === "rtl" ? LTR_RUN : RTL_RUN;
    const own = base === "rtl" ? RTL_CHAR : new RegExp(`[${LTR}]`);
    const segments = [];
    let cursor = 0;
    pattern.lastIndex = 0;
    let match;
    while ((match = pattern.exec(line))) {
      let start = match.index;
      let end = start + match[0].length;
      const before = line.slice(cursor, start).match(OPENING);
      if (before) start -= before[0].length;
      const after = line.slice(end).match(CLOSING);
      if (after && own.test(line.slice(end + after[0].length))) end += after[0].length;
      if (start > cursor) segments.push({ text: line.slice(cursor, start), dir: null });
      segments.push({ text: line.slice(start, end), dir: runDir });
      cursor = end;
      pattern.lastIndex = end;
    }
    if (cursor < line.length) segments.push({ text: line.slice(cursor), dir: null });
    return { dir: base, segments };
  }

  function segment(text) {
    return String(text == null ? "" : text).split("\n").map(segmentLine);
  }

  /* HTML for a message: one block per line, opposite runs in <bdi>. */
  function toHtml(text) {
    return segment(text).map(({ dir, segments }) => {
      const inner = segments.map((part) => part.dir
        ? `<bdi dir="${part.dir}">${escapeHtml(part.text)}</bdi>`
        : escapeHtml(part.text)).join("");
      return `<span class="bidi-line"${dir ? ` dir="${dir}"` : ""}>${inner}</span>`;
    }).join("");
  }

  const api = { segment, segmentLine, toHtml, lineDirection };
  if (typeof module !== "undefined" && module.exports) module.exports = api;
  else root.EchonBidi = api;
})(typeof window !== "undefined" ? window : globalThis);
