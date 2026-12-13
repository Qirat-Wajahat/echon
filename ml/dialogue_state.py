"""Conversation state for the local reply planner.

ml/dialogue.py reads one message ("what is this message doing?"). This module
reads the conversation so far, so the planner can stay on the thread:

  topic           what the user is talking about, taken from their own words
                  and turned to ECHON's point of view, in the script it was
                  written in: "my supervisor" -> "your supervisor",
                  "mera presentation" -> "aap ke presentation",
                  "میرا laptop" -> "آپ کے laptop", "What is overfitting?" ->
                  "overfitting". A short follow-up without its own topic
                  ("what should I do?", "how can I avoid it?") inherits the
                  topic of the previous one or two user turns.
  thread_negative one of the last five turns carried a negative emotion and
                  no happy turn came after it. Five, not two: a "yeah" or "ok"
                  in between does not end a difficult conversation.
  still           "still sad", "abhi bhi", "اب بھی"
  contrast        the message starts with "but", "lekin", "magar", "لیکن"
  own_plan        "decided" ("I'll start with...", "karunga") or "tentative"
                  ("maybe I should...", "shayad mujhe...")
  followup_of_lookup  the inherited topic came from a question ECHON could
                  not answer, so the follow-up is about the same subject

Everything is rules over the text ECHON already has; nothing here decides an
emotion. Urdu possessives are given in the oblique form ("aap ke", "آپ کے")
because every template that uses a Urdu topic puts a postposition after it
("... ke baare mein", "... کے ساتھ").
"""

import re

from ml.conversation_intent import is_correction_text

NEGATIVE_EMOTIONS = {"sad", "angry", "fearful", "disgust"}
FOLLOWUP_TOKENS = 7
THREAD_WINDOW = 5


def thread_is_negative(history: list[dict]) -> bool:
    """A recent negative turn with no happy turn after it. Turns up to the
    user's latest correction ("there is no fight", "it didn't hurt") do not
    count: the user has said the earlier reading was wrong."""
    corrected = [index for index, turn in enumerate(history)
                 if index > 0 and (turn.get("strategy") == "accept_correction"
                                   or is_correction_text(turn.get("text") or ""))]
    if corrected:
        history = history[corrected[-1] + 1:]
    emotions = [turn.get("emotion") for turn in history[-THREAD_WINDOW:]]
    negative = [index for index, emotion in enumerate(emotions) if emotion in NEGATIVE_EMOTIONS]
    return bool(negative) and "happy" not in emotions[negative[-1] + 1:]

# Words that end an English topic phrase ("my parents always ..." -> "my parents").
EN_STOP = set("""
a an the and or but so to of in on at for with from by about into than then as is are was were be been
being am do does did done have has had will would should could can may might must just really always never
often sometimes today tomorrow yesterday tonight now again also too very still even only due because if
when while since until better worse more less much many lot well please why how what which who where i
me my you your he she they them we us it its this that these those not no yes up down out over
""".split())
EN_DETERMINERS = {"my": "your", "our": "your", "the": "the", "this": "this", "that": "that",
                  "these": "these", "those": "those", "two": "the two", "three": "the three", "both": "both"}
EN_LOOKUP = re.compile(
    r"\bwhat (?:is|are|about)\s+(?:an?\s+)?((?:the\s+)?[a-z][a-z0-9\- ]{1,60}?)\s*(?:\?|$|,|\.|!)", re.IGNORECASE)
EN_POSSESSIVE = re.compile(r"\b(my|our|the|this|that|these|those|two|three|both)\s+([a-z][a-z\-']*(?:\s+[a-z][a-z\-']*)?)",
                           re.IGNORECASE)

# Roman Urdu: one noun after the possessive ("mera presentation kal hai").
ROMAN_POSSESSIVE = re.compile(r"\b(mera|meri|mere|hamara|hamari|hamare)\s+([a-z][a-z\-']+)", re.IGNORECASE)
ROMAN_OBLIQUE = {"mera": "aap ke", "mere": "aap ke", "meri": "aap ki",
                 "hamara": "aap ke", "hamare": "aap ke", "hamari": "aap ki"}
ROMAN_STOP = set("""
kal aaj abhi bohat bahut bhi hi to hai hain tha thi the ho hua hui gaya gayi raha rahi se ko ka ki ke
ne mein par aur ya ab
""".split())
URDU_POSSESSIVE = re.compile(r"(میرا|میری|میرے|ہمارا|ہماری|ہمارے)\s+([^\s،۔؟?!,.]+)")
URDU_OBLIQUE = {"میرا": "آپ کے", "میرے": "آپ کے", "میری": "آپ کی",
                "ہمارا": "آپ کے", "ہمارے": "آپ کے", "ہماری": "آپ کی"}
URDU_STOP = {"بہت", "بھی", "ہی", "تو", "ہے", "ہیں", "تھا", "تھی", "کل", "آج", "ابھی", "کو", "کا", "کی", "کے",
             "سے", "نے", "میں", "پر", "اور", "یا"}

STILL = re.compile(r"\bstill\b|\babhi bhi\b|\bab bhi\b|\bab tak\b|اب بھی|ابھی بھی|اب تک", re.IGNORECASE)
CONTRAST = re.compile(r"^\W*(?:but|however|lekin|magar|par|لیکن|مگر|پر)\b|^\W*(?:لیکن|مگر)", re.IGNORECASE)
PLAN_DECIDED = re.compile(
    r"\bi'?ll (?:start|do|try|go|talk|ask|work|begin|finish|call|study|email|write)\b"
    r"|\bi will (?:start|do|try|go|talk|ask|work|begin|finish|call|study|email|write)\b"
    r"|\bi'?m going to (?:start|do|try|talk|ask|work|study|email|write)\b"
    r"|\b(?:karunga|karungi|karoon ?ga|karoon ?gi|karun ?ga|karun ?gi)\b|کروں گا|کروں گی",
    re.IGNORECASE)
PLAN_TENTATIVE = re.compile(
    r"\bmaybe i (?:should|could|can|will|'ll)\b|\bi (?:could|might) (?:try|talk|ask|start|email)\b"
    r"|\bi think i'?ll\b|\bshayad (?:mujhe|main)\b|شاید مجھے|شاید میں",
    re.IGNORECASE)
LOOKUP_STRATEGIES = {"answer_question"}


def _english_topic(text: str) -> tuple[str, str] | None:
    """(phrase, kind): kind "lookup" for "what is / what about X", else "possessive"."""
    match = EN_LOOKUP.search(text)
    if match:
        words = match.group(1).strip().split()
        # Drop trailing filler: "dropout in simple words" -> "dropout".
        while words and words[-1].lower() in EN_STOP:
            words.pop()
        if words and len(words) <= 9 and words[0].lower() not in {"you", "it", "this", "that", "i"} \
                and not (len(words) == 1 and words[0].lower() == "the"):
            return " ".join(words), "lookup"
    for match in EN_POSSESSIVE.finditer(text):
        determiner = match.group(1).lower()
        words = []
        for word in match.group(2).split():
            if word.lower() in EN_STOP or len(word) < 2:
                break
            words.append(word)
        if words:
            return f"{EN_DETERMINERS[determiner]} {' '.join(words)}", "possessive"
    return None


def _roman_topic(text: str) -> str | None:
    for match in ROMAN_POSSESSIVE.finditer(text):
        noun = match.group(2)
        if noun.lower() not in ROMAN_STOP:
            return f"{ROMAN_OBLIQUE[match.group(1).lower()]} {noun}"
    return None


def _urdu_topic(text: str) -> str | None:
    for match in URDU_POSSESSIVE.finditer(text):
        noun = match.group(2)
        if noun not in URDU_STOP:
            return f"{URDU_OBLIQUE[match.group(1)]} {noun}"
    return None


def extract_topic(text: str) -> dict:
    """Topic phrases by script: {"en": ..., "roman": ..., "urdu": ...}, plus
    "en_kind" ("lookup" or "possessive") for an English topic; a script with
    no topic is left out."""
    text = text or ""
    topics = {}
    english = _english_topic(text)
    if english:
        topics["en"], topics["en_kind"] = english
    for script, phrase in (("roman", _roman_topic(text)), ("urdu", _urdu_topic(text))):
        if phrase:
            topics[script] = phrase
    return topics


def track_state(text: str, history: list[dict] | None = None, dialogue: dict | None = None) -> dict:
    """Conversation state for this message (see module docstring)."""
    history = history or []
    tokens = re.findall(r"[\w']+", text or "")
    own_topic = extract_topic(text)
    topic, inherited, followup_of_lookup = own_topic, False, False
    if not own_topic and history and len(tokens) <= FOLLOWUP_TOKENS:
        # Look back up to two user turns: "what should I do?" after
        # "my supervisor never replies" is about the supervisor.
        for offset, turn in enumerate(reversed(history[-2:])):
            earlier = extract_topic(turn.get("text") or "")
            if earlier:
                topic, inherited = earlier, True
                followup_of_lookup = offset == 0 and turn.get("strategy") in LOOKUP_STRATEGIES
                break
    personal = bool(dialogue) and (dialogue.get("has_affect_words") or dialogue.get("has_anger_words"))
    own_plan = None
    if not personal and not (dialogue or {}).get("act") in {"question", "advice_request"}:
        if PLAN_DECIDED.search(text or ""):
            own_plan = "decided"
        elif PLAN_TENTATIVE.search(text or ""):
            own_plan = "tentative"
    return {
        "topic": topic,
        "topic_inherited": inherited,
        "followup_of_lookup": followup_of_lookup,
        "thread_negative": thread_is_negative(history),
        "still": bool(history) and bool(STILL.search(text or "")),
        "contrast": bool(history) and bool(CONTRAST.search(text or "")),
        "own_plan": own_plan,
        "last_strategy": history[-1].get("strategy") if history else None,
    }
