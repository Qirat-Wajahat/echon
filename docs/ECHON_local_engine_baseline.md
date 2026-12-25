# ECHON local conversational engine — baseline assessment

> **Historical report.** It describes ECHON when it was written, and parts have changed since. For ECHON as it is now, see the [project overview](PROJECT_OVERVIEW.md), [models](MODELS_AND_AI.md) and the [multimodal upgrade](ECHON_multimodal_upgrade.md).

Read-only assessment, 10 Dec 2026, branch `echon-multilingual-conversation` (working tree as it stood, including
the uncommitted `ml/dialogue.py` work). No code, model, or weight was changed. Groq was disabled four ways:
`ECHON_LLM_ENABLED=0`, `GROQ_API_KEY` removed from the environment, `.env` never loaded (the harness imports
`backend/pipeline.py`, not `main.py`), and all non-localhost network connections blocked. Every one of the 73
replies reported `response_source == "planner"`.

- Conversation set (hand-labelled before running): `ml/data/eval/local_engine_baseline.json`
- Full per-turn results + manual ratings: `ml/reports/local_engine_baseline_v1.json`

---

## 1. Current architecture (text path, `/chat`)

```
message + history[{text, emotion, response, strategy}]  (frontend: last 10 completed turns)
  │
  ├─ ml/dialogue.py  detect_dialogue_act(text, history)      rules, ~0.5 ms
  │     act, relation to previous turn, physical states, affect words,
  │     previous reply was suggestion/question
  ├─ ml/text_emotion.py  analyze_text(text, dialogue)          transformer, ~29 ms
  │     language ID per clause → Roman Urdu transliteration → 28 GoEmotions labels
  │     → six emotions, uncertain/evidence flags, reply language
  ├─ ml/fusion.py (text only here) → ml/disagreement.py
  └─ ml/responses.py  plan_response → generate_response_plan
        fixed priority: crisis → planning keywords → advice → question → disagreement
        clarify → conversational act → cautious → mood-transition rules → reflect + ask
        renders 1–2 phrase "slots" from PHRASES[language] (5 language styles)
        avoids phrases said in the last 3 replies
  (ml/llm_responder.py would rephrase with Groq when enabled — off for this test)
```

What history actually reaches the decision: **only previous emotion labels and previous reply strings**
(for repetition avoidance), plus the previous reply for "was it a suggestion/question" in `dialogue.py`.
Previous user *text* is used only for a word-overlap "continuation" check. Nothing about topic, entities,
or what was asked is carried forward.

## 2. Test set

34 conversations, 73 turns. Categories: single questions (5), advice (5), multi-turn advice (1 × 4 turns),
acknowledgments (3), follow-up questions (4), topic changes (3), multi-turn support (4), greetings (3),
disagreement (1), clarification (1), safety (1), repetition stress (2), keyword trap (1).
Input languages by turn: English 40, Roman Urdu 18, Urdu script 8, Urdu script + English 3, Roman Urdu +
English 4.

Each turn carries a hand-written expected dialogue act, expected reply language, and a "need"
(answer / advise / support / acknowledge / thank / greet / state / continue / clarify / crisis).

**Quality rating** (manual, by me, single rater, not blind — treat as indicative):
2 = does what the message needs and fits its content; 1 = right kind of reply but generic or slightly off;
0 = need unmet or the reply shows a misreading. "Misread" is flagged separately.

## 3. Baseline results

| Metric | Value |
|---|---|
| Mean reply quality (0–2) | **0.78** |
| Good replies (2) | 23% |
| Need unmet (0) | **45%** (33 / 73) |
| Replies showing a misreading | 29% |
| Questions actually answered | **0 / 11** |
| Context-dependent turns where the reply carries the thread | **0 yes, 2 partial, 18 no** (of 20) |
| Dialogue-act accuracy | 75% |
| Reply language — strict labels | 90% |
| Reply language — Roman Urdu vs Roman+English treated as equivalent | **99%** (1 failure: `assalam o alaikum` → English) |
| Distinct replies / all replies | 53% |
| Exact repeat of an earlier reply in the same conversation | 7.7% of later turns |
| Same reply as the immediately previous turn | 2.6% |
| Most frequent reply | "Okay, I'm with you. What's on your mind?" ×7 |
| Latency per reply, median / p95 / max | **27.6 / 31.2 / 37.0 ms** (CPU) |
| — of which dialogue rules | 0.45 ms |
| — of which text-emotion model | ~29 ms (measured separately, overlaps) |

Quality by need: thanks 2.0, crisis 2.0, state 1.33, support 1.20, acknowledge 0.91, continue 0.75,
advise 0.55, answer **0.09**, greet **0.0**, clarify **0.0**.
By position: first turns 0.85, later turns 0.72 — quality drops as the conversation goes on.
By input language: Urdu script had the highest misread rate (50%), mostly from one bug (§4, R1).

Strategy use: `reflect_explore` 34 of 73 turns; `answer_question` 11 (always the same deflection);
`advice` 8 (always the same generic template per language).

What works: safety detection, thanks, physical-state acknowledgment, simple sad disclosures
("I feel like nobody listens to me at home" → "That sounds really heavy. Would you like to tell me more?"),
and reply language/script, which is almost always right.

## 4. Where it fails — root causes

All 33 failed turns map to one cause each:

| # | Root cause | Failed turns | Example |
|---|---|---|---|
| R3 | **No strategy for greetings, small talk, questions about ECHON itself, leave-taking, or "what do you mean?" about its own reply** — they fall through to "what's on your mind?" or the lookup deflection | 9 | `how are you?` → "That's a good question. I can't look things up right now…" |
| R4 | **No knowledge source at all.** `answer_question` is one fixed deflection; `advice` is one fixed generic template | 7 | `What is overfitting?` → deflection; `How can I avoid it?` → "pin down what exactly needs to change…" |
| R2 | **Dialogue-act lexicon gaps** (advice and agreement phrasings) | 4 | `mujhe interview ke liye tips chahiye` → information; `ok I'll start with the database one` → information |
| R5 | **Mood-transition rule misfires**: `dropped` fires whenever the current turn is negative and the previous was neutral/happy — i.e. inside one ongoing sad thread. 4 of 4 uses were wrong | 4 | `I don't know, it just hurts` → "Something seems to have shifted since a moment ago." |
| R1 | **Bug: `normalize_urdu` replaces `؟` with a space** (`ml/urdu_text.py:23`). Both `dialogue.py` and `detect_response_intent` look for questions only after normalising, so no Urdu-script question is ever detected | 3 | `پاکستان کا دارالحکومت کیا ہے؟` → "ٹھیک ہے، بات سمجھ آ گئی۔" |
| R7 | **Emotion model labels non-emotional content** (GoEmotions: admiration, pride, disappointment) | 3 | `aaj office mein bohat kaam tha` → admiration 0.70 → "Yeh waqai ek bari kamyabi hai" ("a big achievement"); `I'm so done with this` → "That sounds really lovely" |
| R6 | **Bare "yes" after any bot question becomes agreement**, and the agreement phrases assume a proposal was made | 2 | "Would you like to tell me more?" → `ہاں` → "ٹھیک ہے، یہی بہتر رہے گا" ("that will be best") |
| R8 | **Planning keywords** (`laptop`, `machine learning`, `ml`, `plan`) trigger a fixed deadline-planning reply | 1 | "I'm writing my machine learning report on my laptop and it's going really well" → "It sounds like you are deciding between two tasks…" |

Context loss (cross-cutting): the planner cannot refer to anything the user said, because replies are
whole pre-written sentences with no slots, and the only memory it has is previous emotion labels.
Pronoun follow-ups (`How can I avoid it?`, `اس کو fast کیسے کروں؟`) are labelled `new_topic`.
Repetition: banks hold 1–3 options per slot and `advice`/`answer_question` are excluded from the
repetition fallback, so the same deflection repeats verbatim within a conversation (c13).

## 5. Can `dialogue.py` and `responses.py` be improved, or are new modules justified?

- **`dialogue.py` — improve, don't replace.** It is fast (0.45 ms), the act set is right, and most misses
  are lexicon gaps plus the `؟` bug. Act accuracy 75% here vs 100% on its own dev set shows the patterns
  overfit the phrasings they were written for.
- **`responses.py` — needs restructuring, not just more phrases.** The fixed-priority if-chain and
  sentence-level templates cannot (a) refer to user content, (b) handle greetings/meta questions, or
  (c) give topic-specific advice. Adding branches to the chain will keep producing interactions like R5/R8.
- **One new module is justified: a dialogue-state tracker.** Today "state" is just a list of emotion
  labels. A small rule-based state (`ml/dialogue_state.py`): current topic and key noun phrases, what the
  bot last did (asked open question / proposed something / gave advice), the emotional thread
  (rolling, not last-turn), pending user question. It would fix R5, R6 and the pronoun follow-ups, and
  give the planner something to refer to.
- **One new data asset is justified: a curated response library** (a JSON file, not code) of topic-specific
  advice and answers about ECHON itself, in all five language styles.
- **No new ML model is justified yet.** Latency headroom is huge (27 ms), and the failures are mostly
  rules/data, not model capacity.

## 6. What needs code, data, or training

| Improvement | Code | Data | Training |
|---|---|---|---|
| Keep `؟` / `?` as a question signal (R1) | ✔ small | | |
| Greeting, small talk, self-questions, leave-taking, "what do you mean?" (R3) | ✔ | phrase banks (5 styles) | |
| Mood-transition rule only on a real shift (R5) | ✔ small | | |
| "Yes" after an open question = acknowledgment, after a proposal = agreement (R6) | ✔ small | | |
| Remove/narrow planning keywords (R8) | ✔ small | | |
| Dialogue-state tracker; pronoun follow-ups; reply slots that echo user content | ✔ | | |
| Act lexicon coverage (R2) | | ✔ more patterns, Roman Urdu variants | |
| Topic-specific advice (sleep, exams, interviews, focus, anxiety before presenting, supervisors…) | | ✔ curated library | |
| Larger phrase banks to reduce repetition | | ✔ | |
| Robust dialogue acts beyond hand rules | | ✔ ~1–2k labelled multilingual turns | ✔ only if rules plateau (small classifier on CPU) |
| Emotion model mislabelling non-emotional statements (R7) | partial (gate on evidence) | ✔ Urdu/Roman conversational labels | ✔ fine-tuning needed for a real fix |
| Answering open factual/technical questions (R4) | | | ✔ needs a generative model — this is what Groq is for; a local LLM would mean a download and CPU cost |

Honest limit: a template engine cannot answer "What is overfitting?". Locally, the best achievable is an
honest, specific "I can't answer factual questions offline" plus anything in the curated library.
The 7 R4 turns will stay unmet without Groq.

## 7. Recommended architecture

```
text + history
  ├─ normalise (keeping punctuation features: ? ؟ ! …)
  ├─ dialogue.py            act + relation              (improved lexicons)
  ├─ dialogue_state.py NEW  topic, key phrases, last bot move, emotional thread, pending question
  ├─ text_emotion.py        unchanged model; evidence gate
  └─ planner (responses.py restructured)
        intent router → handler per need:
          safety | greet/small-talk | about-ECHON | answer (library, else honest out-of-scope)
          advise (library by topic) | support (thread-aware) | acknowledge/agree/thank
          clarify (incl. explaining its own last reply) | state | close
        realiser: templates with slots ({topic}, {thing}) in 5 language styles
        repetition control over the whole conversation
  └─ optional Groq rephrasing / open-domain answers (unchanged role; never emotion scores)
```

## 8. Prioritised implementation plan

Turn counts are failed turns in this baseline that each step targets, not a promised improvement;
re-run the baseline after each step.

1. **Make the baseline repeatable** — move the harness into `ml/scripts/` *(done: §10)*, and add a second
   held-out set written by someone else, with a second rater, before tuning on this one *(not done — needs
   another person)*.
2. **Quick fixes, code only (targets 19 of 33 failed turns):** keep `؟` as a question signal (R1, 3);
   greeting / small-talk / about-ECHON / leave-taking / "what do you mean?" handlers (R3, 9); fix the
   `dropped` rule (R5, 4); yes-after-open-question (R6, 2); narrow planning keywords (R8, 1).
   Add a regression test for each.
3. **Dialogue state tracker + slot templates** — targets the 18 context-loss turns and pronoun follow-ups *(done: §11)*.
4. **Lexicon expansion + curated advice library** — targets R2 (4) and the generic-advice turns rated 1 *(done: §12)*.
5. **Repetition control** across the whole conversation, larger banks *(done: §13)*.
6. **Evidence gate for R7** (don't build a reply on a single non-emotional label with moderate score) *(done: §14)*;
   start collecting Urdu/Roman conversational emotion labels.
7. **Only if rules plateau:** train a small multilingual dialogue-act classifier from collected data;
   later, fine-tune the text emotion model. Keep open-domain answering with Groq.

## 9. Caveats

- One rater (the assessor), not blind; ratings and expected labels may share the assessor's bias.
- 73 turns is small; differences of a few turns are within noise.
- Strict reply-language labels counted loanword-heavy Roman Urdu ("presentation", "tension") as
  code-switched; the tolerant figure is the fairer one.
- Text path only; voice adds transcription errors on top of these results.

---

## 10. After plan steps 1–2 (v2)

**Step 1 — repeatable evaluation.** `ml/scripts/eval_local_engine.py` runs the set with the same Groq
lockout and writes `ml/reports/local_engine_<label>.json`. Manual ratings live in
`ml/data/eval/local_engine_ratings.json`, stored with the exact reply they rate; when a change alters a
reply, that turn is listed as unrated instead of keeping an old score. Re-running on the unchanged code
reproduced the baseline exactly (73/73 identical replies, `local_engine_v1_repro.json`).
Not done: a held-out set written and rated by someone other than the assessor.

**Step 2 — code-only fixes** (`ml/dialogue.py`, `ml/responses.py`, plus the new move passed to the Groq
context in `ml/llm_responder.py`):

| Cause | Fix |
|---|---|
| R1 | Question marks (`?` `؟`) are checked on the raw text; Urdu question words at the start count. `normalize_urdu` itself is unchanged (other code relies on it). |
| R3 | New `social` field from `dialogue.py`: salam, greeting, how_are_you, about_echon (identity / abilities / languages), closing, meta_clarification. Greetings count only on their own (≤3 words) or with "how are you", and not when the message carries feelings or a physical state. Replies in all five language styles; "what do you mean?" explains the previous reply according to its strategy. |
| R5 | "Something has shifted" only when none of the last three turns was negative. |
| R6 | "Yes" after an open question → acknowledgment with "Go ahead, I'm listening."; after a suggestion or an offer of help → agreement (unchanged). |
| R8 | `laptop`, `ml`, `machine learning`, `text mining` removed from planning triggers; explicit decision phrases added ("deciding between", "can't decide", …). |

Tests: `tests/test_local_engine_fixes.py` (17 tests, including traps such as "hi, I failed my exam today"
and "how are you supposed to study with this noise"). Full suite **184 passed** (167 before + 17); the two
existing tests that pinned this behaviour (`test_mood_shift_is_noticed`, the planning tests in
`test_multilingual_response.py`) pass unchanged. The earlier conversation dev and held-out sets still score
1.0 on act, emotion and language.

**Results, same 73 turns** (20 replies changed and were rated with the same rubric, same single rater):

| Metric | v1 baseline | v2 |
|---|---|---|
| Mean reply quality (0–2) | 0.78 | **1.14** |
| Good replies (2) | 23% | 38% |
| Need unmet (0) | 45% | **25%** |
| Replies showing a misreading | 29% | **11%** |
| Dialogue-act accuracy | 75% | 78% |
| Reply language (tolerant) | 99% | 99% (same `assalam o alaikum` case) |
| Distinct replies | 53% | 63% |
| Exact repeat within a conversation | 7.7% | 10.3% (worse: c30.4 now repeats c30.1) |
| Context carried (of 20) | 0 yes / 2 partial | 1 yes / 3 partial |
| Quality by need — greet | 0.0 | 1.8 |
| — acknowledge | 0.91 | 1.45 |
| — support | 1.20 | 1.40 |
| — answer | 0.09 | 0.64 (questions about ECHON; **factual questions answered: still 0 of 8**) |
| — advise | 0.55 | 0.55 |
| Rules (dialogue + planner) cost per message | — | ~0.5 ms |

End-to-end latency is dominated by the emotion model and varied between runs of identical model code
(medians 27.6, 108.9 and 60.5 ms) because of machine load, so run-to-run latency differences are not
attributable to these changes.

Still failing after v2 (18 turns at 0): factual/technical questions and advice requests that need content
(R4, plus Urdu advice phrasings like `مجھے کیا کرنا چاہیے` and `کیا آپ بتا سکتے ہیں کہ CV میں کیا لکھوں`, which
are now recognised as questions but get the "can't look things up" deflection — that is the R2 lexicon work
in step 4), the emotion model's misreadings of non-emotional statements (R7), and context loss (step 3).
These are the next steps of §8; the deltas above are measured on the set the fixes were designed from, so
they overstate what a fresh set would show.

---

## 11. After plan step 3 (v3): conversation state

**New module `ml/dialogue_state.py`** (rules only, ~0.1 ms). For each message it reads the conversation and
returns:

- `topic`: what the user is talking about, in their own words, from ECHON's point of view and in the
  script they wrote it in ("my supervisor" → "your supervisor", "mera presentation" → "aap ke presentation",
  "میرا laptop" → "آپ کے laptop", "What is overfitting?" → "overfitting").
- Short follow-ups (≤7 words, no topic of their own) inherit the topic of the last one or two user turns.
  This resolves "what should I do?", "how can I avoid it?" and "اس کو fast کیسے کروں؟".
- `thread_negative`, `still`, `contrast` ("but…", "lekin…", "لیکن…") and `own_plan` (decided or tentative).

**Planner changes (`ml/responses.py`).** Plan parts can carry a `{topic}` slot. When the reply language has
no topic in its own script, the plain phrase is used instead, so English topics never leak into an Urdu
reply. Each new reply type has phrases in all five language styles.

| Situation | Before | Now |
|---|---|---|
| Advice request with a known or inherited topic | generic advice | same advice, naming the topic |
| Factual question / pronoun follow-up to one | "Good question, I can't look things up" | says which subject it can't look up; a different wording for the follow-up, so no verbatim repeat |
| "I mean X, not Y" | generic acknowledgment | "Thanks for clarifying. What's been happening with X?" |
| User states their own plan ("I'll start with…", "maybe I should…") | reflect / advice again | supports it (`support_plan`); not when the message carries distress |
| New detail, "still …" or "but …" inside a negative thread | "What's on your mind?" / "What happened?" again | continues the thread (`thread_continue`) |

Tests: `tests/test_dialogue_state.py` (20 tests). The full suite passes: **204 passed**. The earlier
conversation dev and held-out sets still score 1.0 on every metric. One existing test pinned the advice
wording ("next steps"); the topic version keeps that wording rather than changing the test.

**Results, same 73 turns** (19 replies changed; rated with the same rubric, same single rater):

| Metric | v1 | v2 | v3 |
|---|---|---|---|
| Mean reply quality (0–2) | 0.78 | 1.14 | **1.25** |
| Good replies (2) | 23% | 38% | 47% |
| Need unmet (0) | 45% | 25% | 22% |
| Replies showing a misreading | 29% | 11% | 10% |
| Context carried (of 20 turns that need it): yes / partial / no | 0 / 2 / 18 | 1 / 3 / 16 | **9 / 8 / 3** |
| Context turns whose reply reuses the user's earlier words | — | 5% | 35% |
| Strategy fits the need (automatic) | 73% | 82% | 86% |
| Distinct replies | 53% | 63% | 82% |
| Exact repeat within a conversation | 7.7% | 10.3% | 7.7% |

What it does not fix:
- Factual questions are still unanswered (0 of 8). Naming the subject makes the reply clearer, not
  useful, so those turns stay at 0 (R4).
- Advice is still the same generic text with the topic inserted, so most advice turns stay at 1. This
  needs the curated advice library in step 4.
- Topic extraction is pattern-based. It finds "my/the X" and "what is X". It misses topics given without
  a possessive ("nobody listens to me at home") and keeps only one noun after a Roman/Urdu possessive.
- Groq does not receive the state yet; it already sees the history directly.

As before, these numbers come from the set the work was designed against, and a single, non-blind rater
scored them. A set written by someone else is still the missing check.

---

## 12. After plan step 4 (v4): advice lexicon and curated advice

**New module `ml/advice_library.py`.**

- **One shared list of advice-request phrases.** `ml/dialogue.py` and `ml/responses.py` both import it,
  so they can no longer drift apart. New phrasings:
  - Urdu: "مجھے کیا کرنا چاہیے", "کیا لکھوں", "کون سی کتاب پڑھوں", "بتا سکتے ہیں کہ", "ٹپس".
  - Roman Urdu: "tips chahiye", "kya karna chahiye", "kaun si … parhun", "bataiye ke kya…".
  - English: "how to …", "tips for", "any suggestions", "recommend me".

  Checked against all 61 non-advice turns in the three evaluation sets: 0 false positives. Two English
  traps found while testing were fixed: "how to say this, I just feel empty" and "no tips for you".
- **Curated advice for 11 common student situations**, each in English, Urdu script and Roman Urdu: sleep,
  presentation nerves, competing deadlines, study plan / exam / focus, interview, salary question, CV,
  someone not replying (supervisor), slow laptop, being compared by parents, and choosing a book. Mixed
  messages get the advice in the script they mostly use. The advice is everyday guidance with a closing
  question. Nothing medical goes beyond "see a doctor if it lasts weeks".

**How the planner uses it.**

- An advice request is matched to an entry from its own words. A short follow-up ("Which one should I
  start with?", "what should I do?", "اس کو fast کیسے کروں؟") is matched from the last two user messages.
- A question inside an advice thread that names a known situation counts as an advice request, for
  example "aur agar woh salary ka poochen to?" after interview tips.
- Negative feelings are still reflected first. Crisis still wins.
- The same entry is not given twice within the last three replies; the general advice is used instead.
- Technical how-to requests ("python mein list sort … kaise karun?") get the honest "can't look that up"
  reply instead of life advice.
- Requests that match no entry keep the general advice from step 3, with the topic named.

Tests: `tests/test_advice_library.py` (14 tests). Two step-3 tests used situations that now have library
entries, so they were moved to situations without one (roommate, scooter); they still check the same
template path. Full suite **218 passed**; the earlier conversation sets still score 1.0.

**Results, same 73 turns** (12 replies changed; same rubric, same single rater):

| Metric | v1 | v2 | v3 | v4 |
|---|---|---|---|---|
| Mean reply quality (0–2) | 0.78 | 1.14 | 1.25 | **1.45** |
| Good replies (2) | 23% | 38% | 47% | 60% |
| Need unmet (0) | 45% | 25% | 22% | **15%** |
| Replies showing a misreading | 29% | 11% | 10% | 5% |
| Quality when advice was asked for (11 turns) | 0.55 | 0.55 | 0.55 | **1.91** |
| Quality when a fact was asked for (11 turns) | 0.09 | 0.64 | 0.64 | 0.64 |
| Context carried (of 20): yes / partial / no | 0 / 2 / 18 | 1 / 3 / 16 | 9 / 8 / 3 | 11 / 7 / 2 |
| Dialogue-act accuracy | 75% | 78% | 78% | 84% |
| Strategy fits the need | 73% | 82% | 86% | 95% |
| Distinct replies | 53% | 63% | 82% | 86% |

The automatic "reply reuses the user's earlier words" figure fell from 35% to 25%. Library advice answers
the situation without echoing the user's wording, and the manual context rating rose over the same turns,
so the drop is expected.

**Caveat, stronger than before.** The advice entries were written for the situations in this set, so the
1.91 on advice requests is close to the best case. A situation outside the 11 entries falls back to the
general advice, which scored 0.55 in v3. The real gain depends on how often users bring up these
situations. A set written by someone else is the only way to measure that.

Still open after v4:
- Factual and technical questions (R4, 0 of 8 answered). This needs a knowledge source; Groq covers it
  when enabled.
- The emotion model misreading plain statements (R7, step 6).
- "assalam o alaikum" getting an English reply (language ID).
- Repetition across longer conversations (step 5).

---

## 13. After plan step 5 (v5): repetition

**Measuring it properly first.**

- The main set's conversations are at most five turns long, too short to show repetition. A new
  development set, `ml/data/eval/long_conversations.json`, has 8 ten-turn conversations: 3 English, 2 Urdu
  script, 2 Roman Urdu and 1 mixed. Each stays on one difficulty and includes short "ok", "yeah", "haan"
  and "جی" turns. It is unlabelled and scored automatically:
  `eval_local_engine.py --data ml/data/eval/long_conversations.json --repetition-only`.
- The harness now passes history the way `backend/main.py` does: the last 10 turns, each reply cut to
  500 characters.
- It also reports **sentence-level** repeats, because replies are built from parts and an exact-reply
  check misses a reused sentence.

**What caused the repeats.**

1. Most supportive replies are a reflect sentence plus an ask sentence, and each emotion had only two of
   each.
2. ECHON took the first wording not used in the last 3 replies, so a wording returned after about four
   turns.
3. An earlier use was recognised only if the whole phrase appeared in an old reply. The backend cuts
   stored replies to 500 characters, so the end of a long reply was invisible to that check.

**Changes (`ml/responses.py`, `ml/dialogue_state.py`).**

- **Least-recently-used choice** over all the history the backend keeps (10 turns): an unused wording
  first, otherwise the one used longest ago.
- **Recognising a phrase as used** by the opening of each of its sentences. A cut-off reply still counts,
  and a filled-in phrase counts even when its topic differs ("I can't look up dropout…" after "…
  overfitting…").
- **More wordings in all five styles** (`MORE_WORDINGS`): each reflect and ask bank goes from 2 to 4 per
  emotion. Acknowledgment, listening, thread follow-ups, "still", comfort, offer and the lookup reply
  (2 → 3) also gain wordings.
- **Negative conversations no longer end because of a few neutral turns.** Reading the long conversations
  showed "Something seems to have shifted" and "What's on your mind?" in the middle of sad conversations:
  three neutral "yeah"/"ok" turns pushed the sad turn out of the 2–3-turn window. A conversation now
  counts as negative if any of the last 5 turns was negative and no happy turn followed it. Both the "mood
  dropped" rule and the thread-continuation rule use this.

Tests: `tests/test_repetition.py` (9 tests). They cover ten-turn conversations in English, Roman Urdu and
Urdu with no repeated sentence, acknowledgments in a row, no "mood shifted" line inside a sad thread while
a real shift is still noticed, least-recently-used choice, cut-off replies, and bank sizes. Full suite
**227 passed**; the earlier conversation sets still score 1.0.

**Long conversations (80 turns, automatic):**

| Metric | before (v4 code) | v5 |
|---|---|---|
| Replies repeating an earlier reply exactly | 15.3% | **0%** |
| Replies reusing an earlier sentence | 16.7% | **0%** |
| "Mood shifted" lines | 6 | 3 |
| Thread-continuing replies | 20 | 31 |

The three remaining "mood shifted" lines follow turns the emotion model labelled neutral or happy, such
as "work has been crazy this week" read as happy and the friend-ignoring messages as neutral. That is R7,
plan step 6.

**Main set, same 73 turns** (5 replies changed, all ones previously marked down for repetition; same rubric
and rater):

| Metric | v1 | v4 | v5 |
|---|---|---|---|
| Mean reply quality (0–2) | 0.78 | 1.45 | **1.49** |
| Good replies (2) | 23% | 60% | 64% |
| Need unmet (0) | 45% | 15% | 15% |
| Context carried (of 20): yes / partial / no | 0 / 2 / 18 | 11 / 7 / 2 | 11 / 8 / 1 |
| Distinct replies | 53% | 86% | 90% |
| Exact repeat within a conversation | 7.7% | 7.7% | **0%** |
| Sentence reuse within a conversation | — | 5.5% | **0%** |
| Median end-to-end latency | — | 44 ms | 34 ms (machine-load noise; the rules cost <1 ms) |

Limits:
- A wording can still return after 4–5 uses of the same bank. In ten turns that did not happen on either
  set, but a 20-turn sad conversation will hear some sentences twice.
- The long set was written by the same person who made the changes, so it is a development set.
- The new wordings are written by hand. Their Urdu and Roman Urdu are worth a check by a fluent speaker,
  like all the earlier phrase banks.

---

## 14. After plan step 6 (v6): emotion evidence check

**What the misreadings had in common.** They were *not* low-confidence readings, so a score threshold
would not catch them. The model is sure of itself: "aaj office mein bohat kaam tha" scores admiration
0.70, and "I'm good, just bored" scores disappointment 0.42, both well above the model's own thresholds.
What they share is that the emotion rests only on labels that **judge a situation** rather than name a
feeling:

- happy: admiration, excitement, pride
- sad: disappointment
- angry: disapproval, annoyance

The message's own words don't back the reading either. The same label shape is also right sometimes
("I failed my driving test" → disappointment → sad), so the check has to look at the words.

**Changes.**

- **`ml/dialogue.py` `word_valence`** says which way the words point: feeling words (English, Urdu
  script, Roman Urdu), phrases ("mood off", "fed up", "not doing well", "اچھا نہیں"), and events ("failed",
  "lardai", "ڈانٹ" on the negative side; "passed", "got the job", "شادی" on the positive side).
- **`ml/text_emotion.py` `emotion_support`**, one of:
  - `words`: the words point the same way;
  - `labels`: a felt label such as sadness, fear or joy is present;
  - `unconfirmed`: only evaluative labels, and the words say nothing either way;
  - `contradicted`: the words point the other way;
  - `not_applicable`: the reading is neutral.

  The model's emotion, scores and labels are reported exactly as before. Nothing is relabelled and
  nothing comes from Groq.
- **Planner (`ml/responses.py`).**
  - An unconfirmed positive or a contradicted reading is answered as neutral.
  - An unconfirmed negative keeps its direction but gets a gentle, non-specific reflection ("That doesn't
    sound easy", "یہ آسان نہیں لگتا", 3 wordings × 5 styles). A situation topic line is kept.
  - Neither can trigger "something has shifted" or the comfort sequence.
  - A positive label contradicted by negative words ("I'm so done with this") gets the gentle negative
    reflection, following the words.
- **History.** `/chat` and `/analyze` now return `reply_emotion`, the emotion the reply acted on, and the
  frontend stores it in the conversation history instead of the raw reading. A gated "happy" therefore
  doesn't end a sad thread on the next turn. With voice, the check applies only when the reply's emotion
  is the text reading and the voice does not independently agree.
- **Groq.** The context includes `text_emotion_support`, and the prompt says not to name an unconfirmed
  emotion.
- **Bug found on the way.** `FIRST_PERSON` (step 4) contained backspace characters instead of `\b`, so its
  English and Roman Urdu words never matched. It is fixed and pinned by a test, and a scan confirmed no
  other source file has the problem.

**How often it fires.** 15 of 153 messages across both sets are unconfirmed or contradicted. Nearly all
are the misreadings found by hand: a busy day read as an achievement, a slow laptop as "really heavy",
boredom as sadness, "I can't do anything" (میں کچھ نہیں کر سکتا) as anger, a mother's illness as anger.

Tests: `tests/test_emotion_support.py` (16 tests) and one regression test for `FIRST_PERSON`. Full suite
**244 passed**; the earlier conversation sets still score 1.0 on emotion, act and language. The gate
doesn't change the model's reading, so emotion accuracy can't move.

**Main set, same 73 turns** (7 replies changed; same rubric and rater):

| Metric | v1 | v5 | v6 |
|---|---|---|---|
| Mean reply quality (0–2) | 0.78 | 1.49 | **1.55** |
| Good replies (2) | 23% | 64% | 64% |
| Need unmet (0) | 45% | 15% | **10%** |
| Replies showing a misreading | 29% | 5.5% | **1.4%** |
| Exact / sentence repeats | 7.7% / — | 0% / 0% | 0% / 0% |

The seven changed replies:
- Four 0-rated misreadings now get gentle generic replies, rated 1 or 2.
- "I can't focus on studying" stays at 2.
- "nothing is helping" drops from 2 to 1: the gentle reflection is followed by a slightly odd question.
- The boredom reply still overstates ("doesn't sound easy"), so it keeps a misread flag.

On the long set, the gated turns lost "That's a real achievement" (crazy work week) and "you got angry"
(میں کچھ نہیں کر سکتا), with no repeats introduced.

**Labels for the next step.** `ml/scripts/emotion_labels.py export` writes
`ml/data/eval/conversational_emotion_labels.json`: all 153 evaluation messages, with Roman Urdu, mixed
and Urdu script first, up to three earlier turns, empty `labels`, and the model's reading for later
analysis. Only evaluation messages are exported, never real users'. Once fluent speakers fill it in
(two per message where possible), `emotion_labels.py report` gives:
- labeller agreement;
- model accuracy by language;
- model accuracy for each `emotion_support` value, which is the real test of this gate. If the gate
  works, accuracy is clearly lower for unconfirmed and contradicted readings.

Until then the gate's value rests on my ratings of the 7 changed main-set turns and a reading of the long set.

**What this does not do.** It doesn't make the model right. It only stops the reply from building on
readings the words don't back. Labelled conversational data (above) and, later, fine-tuning on it are
what would fix the model. That is a training step the user has to decide on.
