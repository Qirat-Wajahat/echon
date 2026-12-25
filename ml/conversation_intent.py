"""What the user wants from this turn, read from their words and the
conversation so far.

ml/dialogue.py says what a message does in the conversation (agreement,
question, disclosure...), ml/text_emotion.py estimates what the words express.
Neither says what kind of reply the person is asking for, and the emotion model
on its own over-reads ordinary situations: "I'm alone and bored" or "I'm hungry,
waiting for my parents" come back as *sad*, and the old planner then answered
with distress lines ("That sounds really heavy", "Things with family can affect
us very deeply") about problems the user never mentioned.

detect_intent() returns one of

  correction      the user corrects ECHON's reading ("there is no fight between
                  us", "it didn't affect me in a way of hurting", "nahi nahi koi
                  masla nahi", "ایسا نہیں ہے")
  medical_urgent  symptoms that need urgent help (chest pain, cannot breathe,
                  fainting, heavy bleeding, stroke or seizure signs); checked
                  first and never treated as a correction
  companionship   the user asks ECHON to just talk / keep them company
                  ("I want you to talk with me", "mujh se baat karo")
  good_news       the user shares something good ("I'm glad my parents are
                  back", "I got the internship", "میں پاس ہو گئی")
  joke            "tell me a joke", "koi lateefa sunao", "لطیفہ سناؤ"
  boredom         "I'm bored", "bore ho raha hoon", "nothing to do"
  advice          a request for help or what to do
  question        a direct question
  physical_need   hunger, tiredness, sleepiness, feeling unwell, being busy,
                  without words of emotional distress
  alone           being home alone / by oneself, without words of distress
                  ("lonely", "sad" make it "support")
  support         words of distress or a bad event ("I failed my test and feel
                  low", "I'm really scared")
  continuation    a follow-up on the current topic
  casual          anything else: an ordinary statement or small talk

plus the evidence it used. It also reports

  distress        the words themselves express distress (feeling words such as
                  sad, scared, lonely, crying, or a bad event). Being alone,
                  hungry, bored or waiting is a situation, not distress.
  negated_feeling the user denies a feeling ("not hurt", "didn't affect me",
                  "bura nahi laga")
  state_subject   "self" or "other": whose physical state it is ("woh bas
                  beemar hai" is about someone else)
  corrections     the user's own correction messages earlier in the
                  conversation, so later replies (and Groq) never contradict them

Rules over the text, like ml/dialogue.py: the cues are a small closed set and
the deployment is CPU-only. Roman Urdu is matched through the Urdu-script
patterns after transliteration (ml/roman_urdu.py), so one pattern covers
"baat karo", "bat karo" and "بات کرو".
"""

import re

from ml.roman_urdu import transliterate_to_urdu
from ml.urdu_text import normalize_urdu

INTENTS = ("medical_urgent", "correction", "companionship", "joke", "good_news", "boredom", "advice", "question",
           "physical_need", "alone", "support", "continuation", "casual")

# --- cue patterns ----------------------------------------------------------
# English patterns run on the lowercased message; Urdu patterns on the message
# with Roman Urdu transliterated to Urdu script.

COMPANIONSHIP_EN = re.compile(
    r"\b(?:talk|chat|speak)\s+(?:with|to)\s+me\b|\bkeep me company\b|\bjust (?:talk|chat)\b"
    r"|\b(?:can|could|will|would) (?:you|u) (?:just )?(?:talk|chat)\b|\bbe my friend\b"
    r"|\bi (?:want|need) (?:someone|somebody) to talk to\b|\blet'?s (?:just )?(?:talk|chat)\b"
    r"|\b(?:baat|bat|baatein|batein|gup ?shup) (?:karo|karein|kro|kren|karen|kar lo|karte hain|kar sakt[aei])\b"
    r"|\b(?:mujh|mujhse|mujh se|mere saath|mere sath)\s+(?:baat|bat|baatein)\b",
    re.IGNORECASE)
# "He won't talk to me" and "dost mujh se baat nahi kar raha" are hurt, not a
# request to chat.
NOT_TALKING = re.compile(
    r"\b(?:won'?t|wouldn'?t|doesn'?t|didn'?t|don'?t|isn'?t|aren'?t|never|not|refus\w+ to|stopped)\s+(?!you\b)(?:\w+\s+){0,2}?"
    r"(?:talk|chat|speak)\w*\s+(?:with|to)\s+me\b"
    r"|\b(?:he|she|they|nobody|no ?one|everyone|people)\s+(?:\w+\s+){0,3}?(?:talk|chat|speak)\w*\s+(?:with|to)\s+me\b"
    r"|\b(?:mujh|mujhse|mujh se|mere saath|mere sath)\s+(?:se\s+)?(?:baat|bat|baatein)\s+(?:(?:hi|bhi|tak)\s+)?"
    r"(?:nahi+n?|nhi|nai|na|band|kar rah\w*|kart[aei]|karn[ae] chh?or)\b"
    r"|مجھ سے (?:بات|باتیں)\s*(?:ہی |بھی |تک )?(?:نہیں|نہ|بند|کر رہ|کرتا|کرتی|کرنا چھوڑ)", re.IGNORECASE)
COMPANIONSHIP_UR = re.compile(r"(?:بات|باتیں|گپ شپ)\s*(?:کرو|کریں|کر لو|کرتے ہیں|کر سکت)|مجھ سے (?:بات|باتیں)|میرے ساتھ (?:بات|باتیں)")

BOREDOM_EN = re.compile(
    r"\b(?:bored|boring|boredom|bore ho|bor ho|bore hor|bore horah|bore ho rah\w*|bore hoti|bore hota|boriyat|boriat|boriyat\w*)\b"
    r"|\bnothing to do\b|\bkuch karne ko nahi\b|\bfaarigh\b|\bfarigh\b", re.IGNORECASE)
BOREDOM_UR = re.compile(r"\bبور\b|بور ہو|بوریت|کرنے کو کچھ نہیں|کچھ کرنے کو نہیں|فارغ")

# Explicit denial of an assumption ECHON may have made.
DENIAL_EN = re.compile(
    r"\bno (?:fight|fighting|problem|issue|argument)s?\b|\bthere(?:'s| is) no (?:fight|problem|issue|argument)\b"
    r"|\bnothing (?:bad|wrong|serious) (?:happened|is going on)\b|\bnothing(?:'s| is) wrong\b"
    r"|\bit'?s not (?:like|that)\b|\bnot like (?:that|they|he|she)\b|\bnot because\b|\bthat'?s not (?:it|what)\b"
    r"|\bi didn'?t mean\b|\bnot what i meant\b|\byou misunderstood\b|\bno no\b"
    r"|\b(?:koi )?(?:masla|masala|problem|issue) nahi\b|\bnahi nahi\b|\baisa nahi\b|\baisi baat nahi\b"
    r"|\bi'?m (?:fine|okay|ok|alright),? (?:really|honestly)\b",
    re.IGNORECASE)
DENIAL_UR = re.compile(r"ایسا نہیں|ایسی (?:کوئی )?بات نہیں|کوئی (?:مسئلہ|مسلہ|پریشانی|لڑائی) نہیں|نہیں نہیں|غلط سمجھ")

# A feeling the user explicitly denies.
NEGATED_FEELING_EN = re.compile(
    r"\b(?:not|never|didn'?t|don'?t|doesn'?t|isn'?t|wasn'?t|no)\b(?:\s+\w+){0,5}?\s+"
    r"(?:hurt|hurting|sad|upset|angry|worried|scared|bother(?:ed)?|affect(?:ed)?|lonely|depressed)\b"
    r"|\b(?:bura|dukh|ghussa) nahi\b",
    re.IGNORECASE)
NEGATED_FEELING_UR = re.compile(r"(?:برا|دکھ|غصہ|اداس) نہیں")

# Words of emotional distress. Situational words (alone, nobody, waiting,
# hungry, bored) are deliberately not here: on their own they describe a
# situation, and the reply should respond to that situation.
DISTRESS_WORDS = {
    "sad", "upset", "scared", "afraid", "frightened", "terrified", "worried", "anxious", "nervous", "stressed",
    "depressed", "lonely", "cry", "crying", "cried", "tears", "hurt", "hurts", "miserable", "heartbroken",
    "hopeless", "panic", "panicking", "overwhelmed", "awful", "terrible", "horrible", "low", "down", "angry",
    "furious", "frustrated", "ashamed", "embarrassed", "embarrassing", "humiliated", "humiliating", "worthless", "jealous", "guilty", "unfair", "hate", "scary",
    "udaas", "udas", "udasi", "udasiyon", "dukhi", "pareshan", "ghussa", "naraz", "tension", "dar", "rona", "sharminda", "sharmindagi", "tanha", "tanhai", "akelapan", "pachtawa", "ghabrahat",
    "اداس", "اداسی", "اداسیوں", "اداسیاں", "دکھ", "دکھی", "غم", "غصہ", "ناراض", "پریشان", "پریشانی", "ڈر", "خوف", "گھبراہٹ",
    "فکر", "مایوس", "رونا", "آنسو", "تنہا", "تنہائی", "شرمندہ", "شرمندگی", "ٹینشن",
}
BAD_EVENTS = re.compile(
    r"\b(?:fail(?:ed|ing)?|lost|rejected|fired|died|passed away|broke up|break ?up|fight|fought|argument"
    r"|ignor(?:e|ed|es|ing) me|mujhe ignore|ghosted|left me out"
    r"|scolded|accident|robbed|cheated|bullied|hospital|surgery|daant\w*|lar(?:ai|aai|ayi)|jhagr\w*|fail ho)\b"
    r"|مجھے ignore|مجھے نظر ?انداز|فیل|لڑائی|جھگڑ|ڈانٹ|ہار گی|ہار گیا|انتقال|حادثہ|ہسپتال|اسپتال", re.IGNORECASE)
GOOD_WORDS = {
    "happy", "glad", "excited", "amazing", "great", "wonderful", "awesome", "fantastic", "thrilled", "delighted",
    "yay", "proud", "relieved", "grateful", "thankful", "lovely",
    "khush", "khushi", "zabardast", "maza",
    "خوش", "خوشی", "زبردست", "مزہ", "شکر", "مبارک",
}
GOOD_EVENTS = re.compile(
    r"\b(?:passed|won|win|finally (?:finished|completed|submitted)"
    r"|(?:finished|completed|submitted) (?:my|our) (?:\w+ )?(?:project|thesis|degree|assignment|exams?|course|report)"
    r"|got (?:the|a|an|my|into) (?:\w+ ){0,2}?(?:job|offer|internship|scholarship|admission|university|grade|award)"
    r"|promoted|promotion|got married|getting married|got engaged|admitted|selected|graduated|new job|(?:are|is) back"
    r"|(?<!\bi )(?<!\bwe )came back|(?<!\bi )(?<!\bwe )got back|(?:going|went) (?:really |so )?well|shaadi (?:tay|tey|fix)\w*|jeet\w*|pass ho\w*|mil gay\w*)\b"
    r"|شادی طے|جیت|پاس ہو|منتخب|کامیاب|واپس آ گئے|واپس آگئے|مل گئی|مل گیا",
    re.IGNORECASE)
# "I haven't passed yet", "job nahi mili", "پاس نہیں ہوا" are not good news.
NOT_YET = re.compile(r"\b(?:not|never|nobody|haven'?t|hasn'?t|hadn'?t|didn'?t|wasn'?t|weren'?t|isn'?t|won'?t|can'?t|nahi+n?)"
                     r"(?:\s+[\w']+){0,2}\s+$")
NOT_AFTER = re.compile(r"\s*(?:nahi+n?|na)\b|\s*(?:نہیں|نہ)(?:\s|$)")
# Symptoms that need urgent medical help, not conversation: chest pain,
# trouble breathing, fainting, heavy bleeding, stroke or seizure signs.
MEDICAL_URGENT_EN = re.compile(
    r"\b(?:chest (?:pain|hurts?|is hurting|feels? tight|tightness|pressure)|pain in my chest"
    r"|can'?t breathe|cannot breathe|can ?not breathe|(?:hard|difficult|trouble|difficulty) (?:to )?breath(?:e|ing)"
    r"|short(?:ness)? of breath|out of breath and dizzy|(?:fainted|passed out|blacked out|unconscious)"
    r"|(?:bleeding (?:a lot|heavily|won'?t stop|that won'?t stop))|heavy bleeding|coughing (?:up )?blood|vomiting blood"
    r"|face (?:is )?drooping|slurred speech|can'?t move my (?:arm|leg|face)|having a seizure|seizure"
    r"|seene (?:mein|me|main) dard|saa?ns (?:nahi|nai|nahin) aa? ?rah\w*|saa?ns lene (?:mein|me) (?:mushkil|takleef)"
    r"|behosh|khoon (?:ruk nahi|band nahi))", re.IGNORECASE)
MEDICAL_URGENT_UR = re.compile(r"سینے میں (?:شدید )?درد|سانس (?:نہیں آ|لینے میں (?:مشکل|تکلیف))|بے ہوش|بیہوش|خون (?:نہیں رک|بند نہیں)")
MEDICAL_NEGATION = re.compile(r"\b(?:no|not|never|without|don'?t have|didn'?t have|isn'?t|nahi|nahin)\b\W+(?:\w+\W+){0,2}$",
                              re.IGNORECASE)
JOKE_EN = re.compile(r"\b(?:tell|say|give|know|share|crack) (?:me |us )?(?:a |another |any |some )?(?:good |funny )?jokes?\b"
                     r"|\bmake me laugh\b|\bsomething funny\b|\b(?:joke|lateefa|latifa|chutkula)\s+(?:suna\w*|sunao|bata\w*)"
                     r"|\bkoi (?:joke|lateefa|latifa|chutkula)\b", re.IGNORECASE)
JOKE_UR = re.compile(r"لطیفہ|لطیفے|چٹکلا|ہنساؤ|کوئی joke")


def has_good_event(text: str) -> bool:
    """True when the text names a real piece of good news (passed, got the
    job, got engaged...), not just enjoying something."""
    lowered = (text or "").lower()
    return bool(GOOD_EVENTS.search(lowered))


def is_medical_urgent(text: str) -> bool:
    """Urgent symptoms, unless the message denies them ("no chest pain")."""
    lowered, urdu, _ = _forms(text)
    for pattern, form in ((MEDICAL_URGENT_EN, lowered), (MEDICAL_URGENT_UR, urdu)):
        for match in pattern.finditer(form):
            if not MEDICAL_NEGATION.search(form[:match.start()]):
                return True
    return False


# Being on your own, said without any distress word.
ALONE_EN = re.compile(r"\b(?:alone|by myself|on my own|nobody (?:is )?(?:here|with me|home|at home)"
                      r"|no ?one (?:is )?(?:here|with me|home|at home)|there nobody|akela|akeli|akele"
                      r"|ghar (?:pe|par|mein) koi nahi)\b", re.IGNORECASE)
ALONE_UR = re.compile(r"اکیلا|اکیلی|اکیلے|گھر (?:پر|پہ|میں) کوئی نہیں")
THIRD_PERSON = re.compile(r"\b(?:he|she|they|him|her|his|my (?:friend|brother|sister|mom|mother|dad|father|parents)"
                          r"|woh|wo|unka|unki|uska|uski|usay|usey)\b|\bوہ\b|ان کی|ان کا|اس کی|اس کا", re.IGNORECASE)
FIRST_PERSON = re.compile(r"\b(?:i|i'm|im|me|my|mujhe|mujh|main|mera|meri)\b|مجھے|میں|میرا|میری", re.IGNORECASE)

WORD = re.compile(r"[\w']+")
CORRECTION_STRATEGIES = {"accept_correction"}


def _forms(text: str) -> tuple[str, str, set[str]]:
    lowered = normalize_urdu(text or "").lower()
    urdu = normalize_urdu(transliterate_to_urdu(text or "", include_ambiguous=True))
    words = set(WORD.findall(lowered)) | set(WORD.findall(urdu))
    return lowered, urdu, words


def _negated(word: str, lowered: str) -> bool:
    """True when the feeling word is denied: "not hurt", "didn't feel sad",
    "udaas nahi"."""
    if re.search(rf"\b(?:not|never|didn'?t|don'?t|doesn'?t|isn'?t|wasn'?t|no)\b(?:\s+[\w']+){{0,5}}?\s+{re.escape(word)}\b",
                 lowered):
        return True
    return bool(re.search(rf"\b{re.escape(word)}\s+(?:nahi|nahin|na)\b", lowered))


def has_distress(text: str) -> bool:
    lowered, urdu, words = _forms(text)
    feeling = [word for word in words & DISTRESS_WORDS if not _negated(word, lowered)]
    return bool(feeling) or bool(BAD_EVENTS.search(lowered)) or bool(BAD_EVENTS.search(urdu))


def _good_event(text: str) -> bool:
    return any(not NOT_YET.search(text[: m.start()]) and not NOT_AFTER.match(text[m.end():])
               for m in GOOD_EVENTS.finditer(text))


def has_good_news(text: str) -> bool:
    lowered, urdu, words = _forms(text)
    good = [word for word in words & GOOD_WORDS if not _negated(word, lowered)]
    return bool(good) or _good_event(lowered) or _good_event(urdu)


def is_correction_text(text: str) -> bool:
    """The message explicitly denies an assumption or a feeling."""
    lowered, urdu, _ = _forms(text)
    return bool(DENIAL_EN.search(lowered) or DENIAL_UR.search(urdu)
                or NEGATED_FEELING_EN.search(lowered) or NEGATED_FEELING_UR.search(urdu))


def earlier_corrections(history: list[dict] | None) -> list[str]:
    """The user's own correction messages earlier in the conversation (only
    after ECHON had replied at least once)."""
    turns = history or []
    return [turn.get("text", "")[:200] for index, turn in enumerate(turns)
            if index > 0 and turn.get("text")
            and (turn.get("strategy") in CORRECTION_STRATEGIES or is_correction_text(turn["text"]))]


def detect_intent(text: str, dialogue: dict | None = None, history: list[dict] | None = None,
                  response_intent: str | None = None) -> dict:
    """See the module docstring. `response_intent` is
    ml.responses.detect_response_intent(text) ("advice", "question",
    "planning", "general")."""
    dialogue = dialogue or {}
    history = history or []
    lowered, urdu, _ = _forms(text)
    act = dialogue.get("act")
    distress = has_distress(text)
    good = has_good_news(text) and not distress
    negated_feeling = bool(NEGATED_FEELING_EN.search(lowered) or NEGATED_FEELING_UR.search(urdu))
    denial = bool(DENIAL_EN.search(lowered) or DENIAL_UR.search(urdu))
    states = dialogue.get("physical_states") or []
    state_subject = "other" if states and THIRD_PERSON.search(text or "") and not FIRST_PERSON.search(text or "") \
        else "self"
    signals = []

    medical_urgent = is_medical_urgent(text)
    if medical_urgent:
        base = "medical_urgent"
    elif (COMPANIONSHIP_EN.search(lowered) or COMPANIONSHIP_UR.search(urdu)) and not (
            NOT_TALKING.search(lowered) or NOT_TALKING.search(urdu)):
        base = "companionship"
    elif JOKE_EN.search(lowered) or JOKE_UR.search(urdu):
        base = "joke"
    elif good and act not in {"question", "advice_request"}:
        base = "good_news"
    elif response_intent == "advice" or act == "advice_request":
        base = "advice"
    elif BOREDOM_EN.search(lowered) or BOREDOM_UR.search(urdu):
        base = "boredom"
    elif response_intent == "question" or act == "question":
        base = "question"
    elif states and not distress:
        base = "physical_need"
    elif (ALONE_EN.search(lowered) or ALONE_UR.search(urdu)) and not distress:
        base = "alone"
    elif distress:
        base = "support"
    elif history and dialogue.get("relation") == "continuation":
        base = "continuation"
    else:
        base = "casual"

    # A correction only exists relative to something ECHON already said. An
    # explicit denial ("there is no fight", "koi masla nahi") is the main point
    # of the message; a denied feeling next to a new request ("it didn't hurt,
    # but I'm bored") keeps that request as the intent and is still recorded.
    corrects_previous = bool(history) and (denial or negated_feeling or act == "clarification")
    if corrects_previous and base != "medical_urgent" and \
            (denial or act == "clarification" or base in {"casual", "support", "continuation", "alone"}):
        intent = "correction"
        signals.append("denial" if denial else "clarification" if act == "clarification" else "negated_feeling")
    else:
        intent = base
        if corrects_previous:
            signals.append("negated_feeling")
    if states:
        signals.append(f"states:{','.join(states)}")
    return {
        "intent": intent,
        "base_intent": base,
        "corrects_previous": corrects_previous,
        "distress": distress,
        "event_described": bool(BAD_EVENTS.search(lowered) or BAD_EVENTS.search(urdu)),
        "medical_urgent": medical_urgent,
        "good_news": good,
        "negated_feeling": negated_feeling,
        "state_subject": state_subject,
        "corrections": earlier_corrections(history) + ([text[:200]] if corrects_previous else []),
        "signals": signals,
    }
