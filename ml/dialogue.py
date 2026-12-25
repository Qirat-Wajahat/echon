"""Conversational function, physical state, and relation to earlier turns.

This is a separate, lightweight layer next to the emotion classifier. It
answers "what is this message doing in the conversation?" rather than "what
does it feel?":

  act                 agreement, disagreement, acknowledgment, thanks,
                      greeting, advice_request, question, clarification,
                      emotional_disclosure, information
  physical_states     tired, sleep, hungry, unwell, busy (a person saying
                      "I'm tired" is describing a state, not an emotion)
  social              conversational moves with their own reply: salam,
                      greeting, how_are_you, about_echon:<kind>, closing,
                      meta_clarification ("what do you mean?")
  relation            new_conversation, responds_to_previous (agreement,
                      disagreement, acknowledgment, an answer), refers_to_previous
                      ("what you said"), continuation (shared topic words), or
                      new_topic

Why rules instead of a model: the acts ECHON needs are signalled by a small,
closed set of phrases ("I think so too", "mujhe bhi yehi lagta hai", "نہیں،
ایسا نہیں"), and the deployment is CPU-only with three models already loaded.
Roman Urdu is matched through the same Urdu-script patterns by transliterating
it first (ml/roman_urdu.py), so one pattern covers "mujhe bhi yehi lagta hai",
"mujha bhi ya hi lagta ha", and "مجھے بھی یہی لگتا ہے".

Earlier turns are used only to describe the *relation* of this message to the
conversation (e.g. agreeing with a suggestion). They never decide the current
emotion.
"""

import re

from ml.advice_library import ADVICE_PATTERNS as SHARED_ADVICE_PATTERNS
from ml.conversation_intent import detect_intent
from ml.roman_urdu import latin_tokens, transliterate_to_urdu
from ml.urdu_text import normalize_urdu

# --- phrase patterns -------------------------------------------------------
# English patterns run on lowercased text; Urdu patterns run on the message
# with Roman Urdu transliterated to Urdu script (both scripts covered).

AGREEMENT_EN = [
    r"\bi think so( too)?\b", r"\bi (?:also )?think (?:the )?same\b", r"\bme too\b", r"\bsame here\b",
    r"\byou'?re right\b", r"\byou are right\b", r"\bthat'?s (?:true|right|so true|a good idea|fair)\b",
    r"^(?:\W*(?:yes|yeah|hmm+|hm|oh)\W+)?(?:exactly|true|so true)\b", r"\bagreed\b", r"\bi agree\b",
    r"^(?:\W*(?:yes|yeah|ok|okay|hmm+|hm)\W+)?(?:that )?makes sense\b", r"\bgood idea\b",
    r"\bsounds (?:about |just )?(?:good|right|fair|like a plan)\b", r"\bso do i\b", r"\bi feel the same\b",
    r"\bfair enough\b", r"^\W*will do\b",
]
AGREEMENT_UR = [
    r"مجھے بھی (?:یہی|یہ ہی|ایسا ہی|ایسا|ایسی ہی|ویسا ہی) (?:لگ|محسوس)",
    r"میں بھی (?:یہی|یہ ہی|ایسا ہی) (?:سوچ|سمجھ|کہ)",
    r"(?:آپ|تم) (?:نے )?(?:صحیح|ٹھیک) (?:کہا|کہہ|ہو|ہیں|بول)",
    r"(?:صحیح|ٹھیک) کہا", r"(?:صحیح|ٹھیک) بات",
    # "bilkul blank ho gayi" (completely blank) is not a yes.
    r"^\W*(?:(?:ہاں|جی|اچھا|یار)\W+){0,2}بالکل(?=\W*$|\s*[،,.۔!]|\s+(?:صحیح|ٹھیک|درست|یہی|ایسا ہی)(?!\s+(?:نہیں|ہوں)))",
    r"\bیہ(?:ی)? (?:تو )?بالکل (?:صحیح|ٹھیک|درست)(?!\s+نہیں)", r"یہی (?:بہتر|ٹھیک|صحیح)",
    r"\bصحیح ہے\b", r"\bہاں (?:یہی|صحیح|ٹھیک|بالکل)",
]
DISAGREEMENT_EN = [
    r"^(?:no|nope|nah)\b(?!\s+(?:idea|problem|worries|way|one|clue|need))", r"\bi don'?t think so\b", r"\bi do not think so\b",
    r"\bthat'?s not (?:true|right|it|what i)\b", r"\bnot really\b", r"\bi disagree\b",
    r"\bi don'?t agree\b", r"\byou'?re wrong\b", r"\bthat won'?t work\b", r"\bnot what i (?:meant|said)\b",
    r"\bi can'?t do that\b", r"\bthat doesn'?t help\b",
]
DISAGREEMENT_UR = [
    r"^نہیں(?=\s*(?:یار|جی|،|,|\.|۔|!|$))", r"\bایسا نہیں\b", r"\bایسی بات نہیں\b", r"\bویسا نہیں\b", r"\bیہ (?:صحیح|ٹھیک) نہیں\b",
    r"\bغلط (?:ہے|کہا|بات)\b", r"\bمتفق نہیں\b", r"\bنہیں مان",
]
ACK_WORDS = {
    # English
    "ok", "okay", "okk", "okey", "k", "kk", "alright", "allright", "fine", "sure", "right", "noted",
    "yes", "yeah", "yep", "yup", "ya", "hmm", "hm", "hmmm", "mm", "mhm", "oh", "ah", "aha", "ohh",
    "cool", "nice", "i", "see", "got", "it", "understood", "well", "so", "then",
    # Roman Urdu (Latin) and Urdu script, after transliteration
    "acha", "achha", "accha", "theek", "thik", "hai", "ji", "jee", "haan", "han", "ہاں", "جی",
    "اچھا", "ٹھیک", "ہے", "اوکے", "چلو", "chalo", "hmmm", "ہمم", "ہوں",
}
ACK_PHRASES = {"i see", "got it", "ok then", "okay then", "oh okay", "oh ok", "alright then"}
THANKS = [r"\bthank", r"\bthanks\b", r"\bthx\b", r"\bty\b", r"شکریہ", r"\bjazak", r"جزاک"]
GREETINGS = [r"^(?:hi|hello|hey|hiya|salam|salaam|assalam\w*|aoa|good (?:morning|evening|afternoon))\b",
             r"^(?:السلام|سلام)"]
CLARIFICATION = [r"\bi mean\b", r"\bi meant\b", r"\bwhat i mean\b", r"\bto clarify\b",
                 r"\bمیرا مطلب\b", r"\bمطلب یہ\b", r"\bمطلب\b"]
REFERS_BACK = [
    r"\bwhat you said\b", r"\byou said\b", r"\bas you said\b", r"\byour (?:suggestion|idea|advice)\b",
    r"\bthat idea\b", r"\bwhat you (?:suggested|mentioned)\b", r"\bwhat do you (?:say|think)\b",
    r"\bwhat you think\b",
    r"آپ نے (?:جو )?کہا", r"تم نے (?:جو )?کہا", r"جو آپ نے", r"جیسا آپ نے", r"آپ کا (?:خیال|مشورہ)",
    r"آپ کیا (?:کہتے|کہتی)", r"کیا خیال ہے",
]
OPINION_QUESTION = [r"\bwhat (?:do )?you (?:say|said|think)\b", r"\bwhat you think\b",
                    r"آپ کیا (?:کہتے|کہتی)", r"کیا خیال ہے"]

# Shared with ml/responses.py (see ml/advice_library.py) so the two never disagree.
ADVICE_PATTERNS = SHARED_ADVICE_PATTERNS
QUESTION_RE = re.compile(
    r"\?|؟|^\s*(?:what|why|how|when|where|who|which|can|could|is|are|do|does|kya|kyun|kaise|kab|kahan|kaun)\b",
    re.IGNORECASE)
# normalize_urdu() turns "؟" into a space, so question marks are checked on the
# raw text; Urdu-script question words are checked at the start of the message.
URDU_QUESTION_START = re.compile(r"^\s*(?:کیا|کیوں|کیسے|کب|کہاں|کون)\s")

# Conversational moves that need their own reply rather than an emotional one.
SALAM = [r"\b(?:as+alam\w*|salam\w*|salaam\w*|aoa)\b", r"السلام", r"^\s*سلام"]
HOW_ARE_YOU = [
    r"\bhow (?:are|r) (?:you|u)\b(?:\s+(?:doing|today|now))?\s*(?:[?.!,]|$)", r"\bhow'?s it going\b",
    r"\bhow are things\b", r"\bhow have you been\b", r"\bwhat'?s up\b", r"\bwassup\b",
    r"\b(?:kya|kia) ha+l\b", r"\b(?:aap|ap|tum|tu)\s+kais[aei]y?\s+(?:ho|hain|hen|hai)\b",
    r"^\W*kais[aei]y?\s+(?:ho|hain|hen)\b",
    r"(?:کیا|کیسا) حال", r"(?:آپ|تم) کیسے (?:ہیں|ہو)", r"^\s*کیسے (?:ہیں|ہو)",
]
ABOUT_ECHON = {
    "identity": [
        r"\bwho are (?:you|u)\b", r"\bwhat(?:'s| is) your name\b", r"\byour name\b",
        r"\bare (?:you|u) (?:a |an )?(?:bot|robot|human|real|person|ai)\b",
        r"\b(?:tumhara|tumhra|aapka|apka|aap ka|ap ka|tera) naa?m\b", r"\b(?:tum|aap|ap) kaun (?:ho|hain|hai)\b",
        r"(?:آپ|تم|تمہارا|آپ کا|تیرا) (?:کا )?نام", r"(?:آپ|تم) کون (?:ہیں|ہو)",
    ],
    "abilities": [
        r"\bwhat (?:can|do) (?:you|u) do\b", r"\bwhat are you for\b", r"\bhow do you work\b",
        r"\b(?:tum|aap|ap) kya kar sakt[ei]\b", r"(?:آپ|تم) کیا کر سکت",
    ],
    "languages": [
        r"\b(?:can|do) (?:you|u) (?:understand|speak|read|know) (?:urdu|english|roman)\b",
        r"\b(?:tum|aap|ap)\b.*\b(?:urdu|english|angrezi)\b.*\b(?:samajh|bol|parh)",
        r"(?:آپ|تم).*(?:اردو|انگریزی).*(?:سمجھ|بول|پڑھ)",
    ],
}
CLOSING = [
    r"\b(?:bye|goodbye|good night|see (?:you|ya)|talk (?:to you )?later|ttyl|gotta go|got to go|i have to go|i need to go)\b",
    r"\b(?:allah|khuda) ?hafiz\b", r"\b(?:ja|jaa) (?:raha|rahi) (?:hoon|hun|hu|hon)\b", r"\b(?:chalta|chalti) (?:hoon|hun|hu)\b",
    r"(?:اللہ|خدا) حافظ", r"جا (?:رہا|رہی) (?:ہوں|ہو)", r"(?:چلتا|چلتی) ہوں",
]
# "What do you mean?" about ECHON's own previous reply.
META_CLARIFICATION = [
    r"^\W*what do (?:you|u) mean\b", r"\bwhat does that mean\b", r"^\W*meaning\W*$",
    r"\bi don'?t (?:get|understand) (?:it|that|you|what you mean)\b",
    r"\bkya matlab\b", r"^\W*matlab\W*$", r"کیا مطلب", r"^\s*مطلب\s*$",
    r"\bsamajh nahi (?:aaya|aya|ayi|aayi)\b", r"سمجھ نہیں (?:آیا|آئی)",
]
# A previous question that offers help: "yes" to it accepts the offer.
OFFER_MARKERS = [
    r"\bwould (?:it|that) help\b", r"\bwould you like (?:some|me|to try)\b", r"\bshall we\b", r"\bshould we\b",
    r"\bwant me to\b", r"\bkya hum\b", r"کیا ہم", r"\bkuch (?:ideas|mashware)\b", r"کچھ (?:مشورے|ideas)",
]

# Words that carry emotional content. When one is present, a short agreement
# or acknowledgment is still allowed to carry emotion ("ok, I'm really upset").
AFFECT_WORDS = {
    "sad", "happy", "glad", "angry", "mad", "upset", "scared", "afraid", "fear", "worried", "anxious",
    "nervous", "stressed", "depressed", "lonely", "hate", "love", "cry", "crying", "hurt", "hurts",
    "excited", "amazing", "awful", "terrible", "horrible", "great", "wonderful", "disgusting", "gross",
    "furious", "annoyed", "frustrated", "miserable", "heartbroken", "proud", "relieved", "ashamed",
    "embarrassed", "jealous", "panic", "panicking", "overwhelmed", "hopeless", "lol", "haha", "hahaha",
    "yay", "ugh", "wow", "feel", "feeling", "felt", "nobody", "ignored", "alone", "unfair", "cares",
    "worthless", "useless", "stuck",
    "خوش", "خوشی", "اداس", "اداسی", "دکھ", "دکھی", "غم", "غصہ", "ناراض", "پریشان", "پریشانی", "ڈر",
    "خوف", "گھبراہٹ", "فکر", "سکون", "مزہ", "پیار", "محبت", "نفرت", "مایوس", "رونا", "رو", "آنسو",
    "تنہا", "اکیلا", "اکیلی", "شرمندہ", "افسوس", "زبردست", "برا", "بری", "تنگ", "بیزار",
}
EMOTIONAL_IDIOMS = re.compile(r"\b(?:tired|sick|fed up|done) (?:of|with)\b|\bfed up\b|تنگ آ")
ANGER_WORDS = {"angry", "mad", "furious", "annoyed", "frustrated", "hate", "غصہ", "ناراض", "نفرت", "تنگ"}

# Which way the words themselves point, used by ml/text_emotion.py to check
# whether a model reading is backed by the message (see word_valence). Words
# are matched on both the original and the Urdu-script form, so Roman Urdu
# ("udaas", "khush") is covered by the Urdu entries where transliteration
# knows the word. "feel" and similar are direction-free and are left out.
POSITIVE_WORDS = {
    "happy", "glad", "love", "loved", "excited", "amazing", "great", "wonderful", "proud", "relieved",
    "lol", "haha", "hahaha", "yay", "awesome", "fantastic", "thrilled", "delighted", "grateful", "thankful",
    "khush", "maza", "mazay", "zabardast",
    "خوش", "خوشی", "سکون", "مزہ", "پیار", "محبت", "زبردست", "شکر",
}
NEGATIVE_WORDS = {
    "sad", "angry", "mad", "upset", "scared", "afraid", "fear", "worried", "anxious", "nervous", "stressed",
    "depressed", "lonely", "hate", "cry", "crying", "hurt", "hurts", "awful", "terrible", "horrible",
    "disgusting", "gross", "furious", "annoyed", "frustrated", "miserable", "heartbroken", "ashamed",
    "embarrassed", "jealous", "panic", "panicking", "overwhelmed", "hopeless", "ugh", "ignored", "alone",
    "unfair", "worthless", "useless", "stuck", "stupid", "tension", "low", "down", "bad", "worst", "nobody",
    "udaas", "dukhi", "pareshan", "ghussa", "naraz", "tang", "bura", "buri",
    "اداس", "اداسی", "دکھ", "دکھی", "غم", "غصہ", "ناراض", "پریشان", "پریشانی", "ڈر", "خوف", "گھبراہٹ", "فکر",
    "نفرت", "مایوس", "رونا", "رو", "آنسو", "تنہا", "اکیلا", "اکیلی", "شرمندہ", "افسوس", "برا", "بری", "تنگ",
    "بیزار", "ٹینشن",
}
NEGATIVE_PHRASES = re.compile(
    r"\b(?:tired|sick|fed up|done) (?:of|with)\b|\bfed up\b|\bmood (?:bohat |bahut |bilkul )?(?:off|kharab|kharaab)\b"
    r"|\bnot (?:(?:doing|feeling) )?(?:good|great|okay|ok|fine|well)\b|\bdil (?:toot|dukh)|تنگ آ|موڈ (?:آف|خراب)|دل (?:ٹوٹ|دکھ)|اچھا نہیں",
    re.IGNORECASE)
# Things that happened, good or bad, that make a matching reading plausible
# even with no feeling words: "I failed my driving test" is disappointing.
NEGATIVE_EVENTS = re.compile(
    r"\b(?:fail(?:ed|ing)?|lost|lose|rejected|fired|died|passed away|broke up|break ?up|fight|fought|argument"
    r"|scolded|missed|accident|robbed|cheated|bullied|daant\w*|lar(?:ai|aai|ayi)|jhagr\w*|fail ho)\b"
    r"|فیل|لڑائی|جھگڑ|ڈانٹ|ہار گی|ہار گیا|انتقال|حادثہ|چھوڑ دیا", re.IGNORECASE)
POSITIVE_EVENTS = re.compile(
    r"\b(?:passed|won|win|got (?:the|a|an|my) (?:job|offer|internship|scholarship|admission)|promoted|promotion"
    r"|married|wedding|engaged|admitted|selected|graduated|new job|(?:going|went) (?:really |so )?well|shaadi|jeet\w*"
    r"|pass ho)\b|شادی|جیت|پاس ہو|منتخب|کامیاب", re.IGNORECASE)

PHYSICAL_STATES = {
    "tired": {"tired", "exhausted", "exhausting", "drained", "fatigued", "worn", "تھک", "تھکا", "تھکی",
              "تھکے", "تھکن"},
    "sleep": {"sleepy", "sleep", "asleep", "nap", "drowsy", "bed", "نیند", "سونا"},
    "hungry": {"hungry", "starving", "بھوک"},
    "unwell": {"sick", "ill", "fever", "headache", "pain", "hurting", "sore", "unwell", "flu", "cold",
               "بیمار", "بخار", "درد"},
    "busy": {"busy", "swamped", "workload", "deadline", "deadlines", "مصروف"},
}

SUGGESTION_MARKERS = [
    r"\btry\b", r"\bmaybe\b", r"\bcould\b", r"\bshould\b", r"\bhow about\b", r"\bconsider\b",
    r"\bbest to\b", r"\bmight help\b", r"\bwhy not\b", r"\bpower nap\b", r"\btake a\b",
    r"بہتر", r"کریں", r"کر لیں", r"لے لیں", r"چاہیے", r"\bbehtar\b", r"\bkar lein\b", r"\ble lein\b",
    r"\bchahiye\b",
]

STOPWORDS = {
    "i", "im", "i'm", "me", "my", "you", "your", "the", "a", "an", "and", "or", "but", "is", "am", "are",
    "was", "were", "be", "to", "of", "in", "on", "at", "for", "it", "its", "it's", "that", "this", "so",
    "too", "now", "just", "what", "do", "did", "have", "has", "had", "not", "no", "yes", "with", "about",
    "can", "will", "would", "should", "could", "get", "getting", "really", "very", "then", "there",
    "میں", "مجھے", "آپ", "تم", "ہے", "ہیں", "ہوں", "تھا", "تھی", "کا", "کی", "کے", "کو", "سے", "نے",
    "پر", "بھی", "ہی", "تو", "یہ", "وہ", "اور", "کیا", "نہیں", "کر", "رہا", "رہی", "رہے", "ہو", "اس",
}

# Agreement sentences such as "hm mujhe bhi yehi lagta hai" run to 7-8 words.
SHORT_MESSAGE_TOKENS = 8


def _any(patterns, text: str) -> bool:
    return any(re.search(pattern, text) for pattern in patterns)


def _forms(text: str) -> tuple[str, str, list[str]]:
    """(lowercase original, Urdu-script form, word tokens of both forms)."""
    lowered = normalize_urdu(text or "").lower()
    urdu = normalize_urdu(transliterate_to_urdu(text or "", include_ambiguous=True)).lower()
    words = re.findall(r"[\w']+", lowered)
    urdu_words = re.findall(r"[\w']+", urdu)
    return lowered, urdu, words + [w for w in urdu_words if w not in words]


def word_valence(text: str) -> dict:
    """Which way the message's own words point: {"positive": bool,
    "negative": bool}, each from feeling words or from events (see the word
    lists above). Both can be true ("I passed but I'm still stressed")."""
    lowered, urdu, words = _forms(text)
    vocabulary = set(words)
    both = (lowered, urdu)
    return {
        "positive": bool(vocabulary & POSITIVE_WORDS) or any(POSITIVE_EVENTS.search(form) for form in both),
        "negative": bool(vocabulary & NEGATIVE_WORDS) or any(NEGATIVE_PHRASES.search(form) for form in both)
                    or any(NEGATIVE_EVENTS.search(form) for form in both),
    }


# A state the user denies ("it didn't affect me in a way of hurting", "not
# tired", "neend nahi aa rahi" is different and keeps "sleep") is not reported.
ENGLISH_NEGATORS = {"not", "never", "didn't", "didnt", "don't", "dont", "doesn't", "doesnt", "isn't", "isnt",
                    "wasn't", "wasnt", "no", "aren't", "arent", "haven't", "havent"}
NEGATION_WINDOW = 8
# "couldn't sleep" is still a sleep problem, so only these states are negatable.
NEGATABLE_STATES = ("tired", "hungry", "unwell")


def _negated_words(text: str) -> set[str]:
    """English words within a few words after a negator ("didn't affect me in
    a way of hurting" -> {"affect", ..., "hurting"})."""
    negated = set()
    # Negation stops at a clause boundary: "not hungry, just tired" keeps "tired".
    for clause in re.split(r"[,.;!?،۔]|\b(?:but|and|just|only|though|lekin|magar|aur)\b", text):
        tokens = re.findall(r"[\w']+", clause)
        for index, token in enumerate(tokens):
            if token in ENGLISH_NEGATORS:
                negated.update(tokens[index + 1:index + 1 + NEGATION_WINDOW])
    return negated
HUNGER_PHRASES = re.compile(
    r"\bnothing to eat\b|\bno food\b|\bkhana (?:abhi tak |abhi )?(?:nahi|nahin)\b|\bkuch khane ko nahi\b"
    r"|کھانے کو کچھ نہیں|کھانا (?:ابھی تک )?نہیں")


def physical_states(text: str) -> list[str]:
    # "sick of", "tired of" are idioms, not physical states.
    text = EMOTIONAL_IDIOMS.sub(" ", (text or "").lower())
    _, _, words = _forms(text)
    vocabulary = set(words)
    negated = _negated_words(text)
    lowered = text
    found = [state for state, cues in PHYSICAL_STATES.items()
             if (vocabulary - negated if state in NEGATABLE_STATES else vocabulary) & cues]
    if "hungry" not in found and HUNGER_PHRASES.search(lowered):
        found.append("hungry")
    if "sleep" not in found and re.search(
            r"\bso (?:hi |he |bhi )?(?:jana|jaun|jaoon|jaon|jau|jaungi|jaunga|jaoun|jayen|jaen)\b|سو (?:ہی |بھی )?جا",
            lowered):
        found.append("sleep")
    if "unwell" not in found and re.search(r"\b(?:neck|back|head|stomach) (?:is )?(?:hurt|pain|ache)", lowered):
        found.append("unwell")
    return found


def _content_words(text: str) -> set[str]:
    _, _, words = _forms(text)
    return {w for w in words if len(w) > 2 and w not in STOPWORDS and not w.isdigit()}


def _is_acknowledgment(lowered: str, words: list[str]) -> bool:
    stripped = re.sub(r"[^\w\s']", " ", lowered).strip()
    if stripped in ACK_PHRASES:
        return True
    tokens = stripped.split()
    return 0 < len(tokens) <= 4 and all(token in ACK_WORDS for token in tokens)


def social_moves(text: str, lowered: str, urdu: str, token_count: int, act: str,
                 personal_content: bool, has_previous_reply: bool) -> list[str]:
    """Conversational moves that need their own reply: "salam", "greeting",
    "how_are_you", "about_echon:<identity|abilities|languages>", "closing",
    "meta_clarification". Greetings, small talk and leave-taking count only
    when the message is just that (short, no feelings or physical states), so
    "hi, I failed my exam" is still answered as a disclosure."""
    both = (lowered, urdu)
    moves = []
    if has_previous_reply and token_count <= 8 and any(_any(META_CLARIFICATION, form) for form in both):
        moves.append("meta_clarification")
    if token_count <= 12:
        for kind, patterns in ABOUT_ECHON.items():
            if any(_any(patterns, form) for form in both):
                moves.append(f"about_echon:{kind}")
                break
    if personal_content:
        return moves
    if token_count <= 8 and act not in {"question", "advice_request"} and any(_any(CLOSING, form) for form in both):
        moves.append("closing")
    if token_count <= 6 and act in {"greeting", "question", "acknowledgment", "information"}:
        how_are_you = any(_any(HOW_ARE_YOU, form) for form in both)
        # A greeting counts on its own ("hi", "assalam o alaikum") or with
        # "how are you"; "hi, I failed my exam" is answered as what it says.
        if token_count <= 3 or how_are_you:
            if any(_any(SALAM, form) for form in both):
                moves.append("salam")
            elif act == "greeting" or _any(GREETINGS, lowered):
                moves.append("greeting")
        if how_are_you:
            moves.append("how_are_you")
    return moves


def detect_dialogue_act(text: str, history: list[dict] | None = None) -> dict:
    """Classify one message's conversational function and its relation to the
    previous turn. Returns a JSON-ready dict (see module docstring)."""
    lowered, urdu, words = _forms(text)
    tokens = latin_tokens(text) + [w for w in re.findall(r"[\w']+", lowered) if not w.isascii()]
    short = len(tokens) <= SHORT_MESSAGE_TOKENS
    very_short = len(tokens) <= 4
    vocabulary = set(words)
    # "tired of", "sick of", "fed up" are emotional idioms, not physical states.
    has_affect = bool(vocabulary & AFFECT_WORDS) or bool(EMOTIONAL_IDIOMS.search(lowered))

    flags = {
        "advice_request": _any(ADVICE_PATTERNS, lowered) or _any(ADVICE_PATTERNS, urdu),
        "question": bool(QUESTION_RE.search(lowered)) or bool(QUESTION_RE.search(text or ""))
                    or bool(URDU_QUESTION_START.search(lowered)) or _any(OPINION_QUESTION, lowered)
                    or _any(OPINION_QUESTION, urdu),
        "disagreement": _any(DISAGREEMENT_EN, lowered) or _any(DISAGREEMENT_UR, urdu),
        "agreement": _any(AGREEMENT_EN, lowered) or _any(AGREEMENT_UR, urdu),
        "clarification": _any(CLARIFICATION, lowered) or _any(CLARIFICATION, urdu),
        "thanks": _any(THANKS, lowered) or _any(THANKS, urdu),
        "greeting": short and _any(GREETINGS, lowered),
        "acknowledgment": _is_acknowledgment(lowered, words) or _is_acknowledgment(urdu, words),
    }
    # "No, I'm fine" disagrees; "no idea" or "not really sure" is not a stance.
    if flags["disagreement"] and flags["agreement"] and re.search(r"\bnot\b", lowered):
        flags["agreement"] = False

    history = history or []
    last = history[-1] if history else {}
    last_reply = (last.get("response") or "").strip()
    previous_question = bool(last_reply) and bool(re.search(r"[?؟]\s*$", last_reply))
    previous_suggestion = bool(last_reply) and (
        _any(SUGGESTION_MARKERS, last_reply.lower()) or _any(SUGGESTION_MARKERS, normalize_urdu(last_reply)))

    previous_offer = previous_question and (
        _any(OFFER_MARKERS, last_reply.lower()) or _any(OFFER_MARKERS, normalize_urdu(last_reply)))

    # A bare "yes" / "haan" after a suggestion or an offer of help is agreement.
    # After an open question ("Would you like to tell me more?") it only means
    # "go on": it stays an acknowledgment.
    if flags["acknowledgment"] and history and (previous_suggestion or previous_offer) and (
            vocabulary & {"yes", "yeah", "yep", "yup", "haan", "ہاں", "جی", "sure", "ok", "okay", "theek",
                          "ٹھیک"}):
        flags["agreement"] = True

    order = ("advice_request", "question", "disagreement", "agreement", "clarification", "thanks",
             "greeting", "acknowledgment")
    detected = [name for name in order if flags[name]]
    if detected:
        act = detected[0]
    else:
        act = "emotional_disclosure" if has_affect else "information"

    refers_back = _any(REFERS_BACK, lowered) or _any(REFERS_BACK, urdu)
    current_words = _content_words(text)
    previous_words = _content_words(f"{last.get('text', '')} {last_reply}") if history else set()
    shared = sorted(current_words & previous_words)
    states = physical_states(text)
    previous_states = physical_states(f"{last.get('text', '')} {last_reply}") if history else []
    if not history:
        relation = "new_conversation"
    elif refers_back:
        relation = "refers_to_previous"
    elif act in {"agreement", "disagreement", "acknowledgment", "thanks"}:
        relation = "responds_to_previous"
    elif shared or (set(states) & set(previous_states)) or (
            set(states) & {"tired", "sleep"} and set(previous_states) & {"tired", "sleep"}):
        relation = "continuation"
    elif previous_question and very_short and act not in {"question", "advice_request"}:
        relation = "responds_to_previous"
    elif very_short:
        # Fragments ("and then?", "kal") lean on the previous turn.
        relation = "continuation"
    else:
        relation = "new_topic"

    social = social_moves(text, lowered, urdu, len(tokens), act, has_affect or bool(states),
                          has_previous_reply=bool(last_reply))

    reading = {
        "act": act,
        "acts": detected or [act],
        "social": social,
        "relation": relation,
        "refers_to_previous": refers_back,
        "physical_states": states,
        "has_affect_words": has_affect,
        "has_anger_words": bool(vocabulary & ANGER_WORDS),
        "word_valence": word_valence(text),
        "short_message": short,
        "previous_suggestion": previous_suggestion,
        "previous_question": previous_question,
        "previous_offer": previous_offer,
        "shared_topic_words": shared[:6],
    }
    # What the user wants from this turn (ml/conversation_intent.py).
    intent = detect_intent(text, reading, history)
    reading.update({
        "intent": intent["intent"],
        "intent_detail": intent,
    })
    return reading


# Acts whose words are about the conversation, not the speaker's feelings.
CONVERSATIONAL_ACTS = {"agreement", "acknowledgment", "thanks", "greeting"}


def is_physical_state_only(dialogue: dict | None) -> bool:
    """True for plain statements of a physical state with no emotion words,
    e.g. "mujhe bohat neend aa rahi hai", "I'm hungry". The classifier tends
    to read tiredness or sleepiness as sadness; without emotional words that
    is a state, not an emotion."""
    return bool(dialogue) and bool(dialogue["physical_states"]) and dialogue["act"] == "information" \
        and dialogue["short_message"] and not dialogue["has_affect_words"]


def is_low_emotional_evidence(dialogue: dict | None) -> bool:
    """True for short conversational moves with no emotion words, e.g.
    "hm mujhe bhi yehi lagta hai", "Acha.", "ok thanks". Their positive model
    labels (amusement, joy, admiration) describe conversational tone, not a
    felt emotion, so they are not reported as happiness."""
    return bool(dialogue) and dialogue["act"] in CONVERSATIONAL_ACTS and dialogue["short_message"] \
        and not dialogue["has_affect_words"]
