"""Finer feelings than the six core emotions.

ECHON combines voice, words and face on six emotions (angry, disgust, fearful,
happy, neutral, sad), because that is what a voice or a face can show. Words can
say much more: "sad" may be lonely, guilty or disappointed, and each deserves a
different answer. This module names that finer feeling on top of the six.

A feeling comes from, in this order:
  1. the user's own words ("I feel so lonely", "ghabrahat ho rahi hai"), unless
     they are negated or about someone else;
  2. the text model's fine labels, but only the ones that proved right at least
     half the time on held-out messages (ml/reports/feelings_eval.json);
  3. surprise seen on the face, when the camera is on.

It must fit the combined emotion (FAMILY): a feeling never contradicts the
reading it is shown with. When nothing fits, there simply is no finer feeling.
"""

import re

from ml.urdu_text import normalize_urdu

# The combined emotions each feeling can go with; the first is its own.
FAMILY = {
    "excited": ("happy",), "grateful": ("happy", "neutral"), "proud": ("happy", "neutral"),
    "loving": ("happy", "neutral"), "relieved": ("happy", "neutral"), "amused": ("happy", "neutral"),
    "hopeful": ("happy", "neutral"), "impressed": ("happy", "neutral"),
    "surprised": ("neutral", "happy", "fearful"), "curious": ("neutral", "happy"),
    "confused": ("neutral", "fearful", "sad"), "bored": ("neutral", "sad"),
    "lonely": ("sad", "neutral", "fearful"), "disappointed": ("sad", "angry", "neutral"), "hurt": ("sad", "angry"),
    "guilty": ("sad", "fearful", "neutral"), "embarrassed": ("sad", "fearful", "angry", "neutral"),
    "grieving": ("sad",), "jealous": ("sad", "angry", "disgust", "neutral"),
    "nervous": ("fearful", "sad", "neutral"), "stressed": ("fearful", "sad", "angry", "neutral"),
    "frustrated": ("angry", "sad", "neutral"),
}
FEELINGS = tuple(FAMILY)

# Text-model label -> (feeling, score it needs). The scores were chosen on
# validation messages; on unseen test messages each label is then right 52% to
# 97% of the time. Left out: annoyance, confusion, nervousness, relief and grief
# (right less than half the time), joy (says no more than "happy") and remorse
# (mostly a polite "sorry", not guilt). Those feelings need the user's own words.
MODEL_FEELINGS = {
    "gratitude": ("grateful", 0.6), "love": ("loving", 0.5), "excitement": ("excited", 0.68),
    "amusement": ("amused", 0.2), "admiration": ("impressed", 0.4), "optimism": ("hopeful", 0.4),
    "pride": ("proud", 0.28), "surprise": ("surprised", 0.5), "curiosity": ("curious", 0.58),
    "disappointment": ("disappointed", 0.48), "embarrassment": ("embarrassed", 0.2),
}

# What people say when they name the feeling. English, Roman Urdu, Urdu script.
WORDS = {
    "lonely": r"lonely|loneliness|(?:feel|feeling|felt|so|completely|all) alone|tanha(?:i|yi)?|akela ?pan|"
              r"(?:bilkul|bohat|bahut|kitn[ai]|itn[ai]) akel[aie]|akel[aie] (?:mehsoos|feel)|تنہا|تنہائی|اکیلا پن|اکیلے پن|"
              r"(?:بالکل|بہت) اکیل[اےی]|اکیل[اےی] محسوس",
    "guilty": r"guilty(?! pleasure)|guilt|ashamed of (?:myself|what i)|(?:all )?my fault|pach?h?tawa|pach?h?ta rah[aie]|meri (?:hi )?ghalti (?:hai|thi)|"
              r"پچھتاوا|پچھتا رہ[اےی]|میری (?:ہی )?غلطی (?:ہے|تھی)",
    "embarrassed": r"embarrass(?:ed|ing|ment)|humiliat(?:ed|ing|ion)|mortified|sharminda|sharmindagi|شرمندہ|شرمندگی",
    "disappointed": r"disappoint(?:ed|ing|ment)|let me down|mayoosi?|maayoosi?|مایوس|مایوسی",
    "grieving": r"griev(?:ing|e)|mourning|passed away|funeral|inteqaa?l|wafaa?t|janaza|lost my (?:mother|father|mom|dad|brother|sister|"
                r"son|daughter|husband|wife|baby|grand\w+|best friend|friend|cat|dog)|(?:mother|father|mom|dad|brother|sister|son|"
                r"daughter|husband|wife|grand\w+|uncle|aunt|friend|cat|dog) (?:has )?(?:just )?died|انتقال|وفات|جنازہ",
    "hurt": r"(?:so |really |feel |felt |feeling )hurt|heartbroken|broke my heart|dil (?:toot|tod|tor)\w*|dil dukh\w*|دل (?:ٹوٹ|توڑ|دکھ)\w*",
    "jealous": r"jealous|envious|envy|(?<!pait me )(?<!pait mein )(?<!seene mein )(?<!aankhon mein )jalan ho\w*|hasad|حسد|جلن ہو\w*",
    "nervous": r"nervous|anxious|anxiety|butterflies in my|ghabra(?:hat|ya|yi|ye)?|ghabrah?at|گھبراہٹ|گھبرا رہ[اےی]",
    "stressed": r"stress(?:ed|ful|ing)?|overwhelm(?:ed|ing)|under (?:so much |a lot of )?pressure|burn(?:t|ed) out|tension (?:ho\w*|hai|mein|main)|"
                r"(?:bohat|bahut|itni) (?:zyada )?tension|ٹینشن|سٹریس|اسٹریس|ذہنی دباؤ",
    "frustrated": r"frustrat(?:ed|ing|ion)|fed up|tang aa ?ga?y?[aie]|had ho gayi|تنگ آ ?گ[یئ]?[اےی]|حد ہو گئی",
    "bored": r"bored|boredom|boring day|bore ho\w*|boriyat|بور ہو\w*|بوریت",
    "confused": r"confused|confusing|samajh nahi+n? aa? ?rah[aie]|کنفیوز|سمجھ نہیں آ رہ[اےی]",
    "surprised": r"(?:so |really |totally |completely )?(?:surprised|shocked|stunned)|(?:didn't|did not|never) (?:expect|see) (?:that|this|it)|"
                 r"hairan|hairat|حیران|حیرت",
    "grateful": r"grateful|thankful|shukar guzar|shukr ?guzar|شکر گزار",
    "proud": r"proud|fakhr|fakhar|فخر",
    "relieved": r"relieved|(?:what a|such a|huge) relief|weight off my|sukoon (?:mila|hua|aa ?gaya)|jaan mein jaan|سکون (?:ملا|ہوا|آ گیا)|جان میں جان",
    "excited": r"excited|can't wait|cannot wait|thrilled|پرجوش|ایکسائیٹڈ",
    "hopeful": r"hopeful|fingers crossed|(?:mujhe|poori) umm?eed hai|(?:مجھے|پوری) امید ہے",
    "loving": r"i love (?:him|her|them|my \w+)|(?:mujhe|main) \w+ ?\w* se (?:bohat |bahut )?(?:pyaar|pyar|mohabbat)|سے (?:بہت )?(?:پیار|محبت)",
}
_WORDS = {name: re.compile(rf"(?<!\w)(?:{pattern})(?!\w)", re.IGNORECASE) for name, pattern in WORDS.items()}
_CLAUSE = re.compile(r"[.!?;,\n؟۔،؛]+|\b(?:but|lekin|magar|because|kyunke)\b|لیکن|مگر|کیونکہ", re.IGNORECASE)
_NOT_BEFORE = re.compile(r"(?:\b(?:not|never|no|isn't|aren't|don't|doesn't|didn't|wasn't|won't|without|stop|stopped|less)\b|\bnahi+n?\b|نہیں)(?:\W+\w+){0,2}\W*$", re.IGNORECASE)
_NOT_AFTER = re.compile(r"^(?:\W+\w+){0,1}\W+(?:nahi+n?|nai|mat|نہیں|مت)\b", re.IGNORECASE)
_ME = re.compile(r"\b(?:i|i'm|im|i've|me|my|we|main|mujhe|mujh|mera|meri|mere|hum|dil|hoon|hun)\b|میں|مجھے|مجھ|میرا|میری|دل|ہوں", re.IGNORECASE)
SHORT_CLAUSE = 6  # "so stressed today": too short to be about anybody else
_OTHERS = re.compile(
    r"\b(?:he|she|they|him|her|them|you|your|are you|(?:is|are|looks?|seems?|was|were) (?:so |very |really |a bit |too )?|"
    r"wo|woh|usko|usey|unko|us|un|aap|tum|behen|bhai|dost|friend|sister|brother|mother|father|mom|dad|ammi|abbu|boss|teacher)\W*(?:\w+\W+){0,3}$"
    r"|(?:وہ|اسے|اس|انہیں|آپ|تم|بہن|بھائی|دوست|امی|ابو)(?:\W+\w+){0,3}\W*$", re.IGNORECASE)
# "This was so embarrassing", "my grandmother passed away": the sentence is about
# something or someone else, the feeling is still the user's.
_SAYS_SITUATION = re.compile(r"(?:ing|ful|ment|fault|died|away|funeral|inteqaa?l|wafaa?t|janaza|انتقال|وفات|جنازہ)$", re.IGNORECASE)


def _about_the_user(before: str, found: str, after: str) -> bool:
    """False for "my sister is nervous"; the feeling must be the user's own."""
    whole = f"{before} {found} {after}"
    if not _ME.search(whole) and len(whole.split()) > SHORT_CLAUSE:
        return False  # "stress often causes nightmares" is not about anyone here
    others = _OTHERS.search(before)
    # "Mujhe apni behen par fakhar hai": "mujhe" is who feels it.
    if not others or _SAYS_SITUATION.search(found) or re.search(r"\bmujhe\b|مجھے", before, re.IGNORECASE):
        return True
    mine = [m.start() for m in _ME.finditer(before)]
    # "my" in "my sister" belongs to the other person.
    return bool(mine) and max(mine) > others.start() and not re.search(r"\b(?:my|mera|meri|mere)\W+\w+\W+(?:is|are|was|were|looks?|seems?)\b", before, re.IGNORECASE)


def named_feelings(text: str) -> list[str]:
    """Feelings the user names about themselves, in the order they are said."""
    found = []
    for clause in _CLAUSE.split(normalize_urdu((text or "").replace("\u2019", "'"))):
        for name, pattern in _WORDS.items():
            match = pattern.search(clause)
            if not match or _NOT_BEFORE.search(clause[: match.start()]) or _NOT_AFTER.search(clause[match.end():]):
                continue
            if _about_the_user(clause[: match.start()], match.group(), clause[match.end():]):
                found.append((clause, match.start(), name))
    names = []
    for _, _, name in found:
        if name not in names:
            names.append(name)
    return names


# "Apni udasiyon ka sabab kya sunaun": plain sadness, spoken of as one's own.
_OWN_SORROW = re.compile(
    r"\b(?:my (?:\w+ )?(?:sadness|sorrows?|grief)|(?:meri|mera|mere|apni|apna|apne) (?:\w+ )?(?:u?daa?si(?:yon|yan|yaan)?|gham(?:on)?|dukh(?:on)?))\b|"
    r"(?<!\w)(?:میری|میرا|میرے|اپنی|اپنا|اپنے) (?:\w+ )?(?:اداسی(?:وں|اں)?|غم(?:وں)?|دکھ(?:وں)?)(?!\w)", re.IGNORECASE)
# "Us ne apni udasi ka bataya" is about somebody else's.
_THEIR_OWN = re.compile(r"\b(?:us ?ne|un ?ho\w* ne|inho\w* ne|wo|woh|aap|tum)\b|(?<!\w)(?:اس نے|اسنے|انہوں نے|وہ|آپ|تم)(?!\w)", re.IGNORECASE)
_SORROW_OVER = re.compile(r"\b(?:gone|over|behind me|faded|khatam|khatm|door ho|chali gayi|chala gaya)\b|ختم|دور ہو|چلی گئی|چلا گیا", re.IGNORECASE)
_STILL = re.compile(r"\b(?:not|never|isn't|won't|nahi+n?)\b|نہیں", re.IGNORECASE)


def names_own_sadness(text: str) -> bool:
    """True when the user speaks of a sadness of their own that is not over."""
    for clause in _CLAUSE.split(normalize_urdu((text or "").replace("\u2019", "'"))):
        match = _OWN_SORROW.search(clause)
        if not match or _THEIR_OWN.search(clause) or _NOT_BEFORE.search(clause[: match.start()]):
            continue
        after = clause[match.end():]
        if not _SORROW_OVER.search(after) or _STILL.search(after):
            return True
    return False


def model_feelings(scores: dict[str, float]) -> list[str]:
    """Feelings the text model is sure enough about, strongest first."""
    sure = [(scores.get(label, 0.0) / needed, feeling) for label, (feeling, needed) in MODEL_FEELINGS.items()
            if scores.get(label, 0.0) >= needed]
    return [feeling for _, feeling in sorted(sure, reverse=True)]


# How surprised the face must look (0 to 1, over its strongest second).
FACE_SURPRISE = 0.6


def choose_feeling(emotion: str | None, words: list[str], model: list[str], face_surprise: float = 0.0) -> dict | None:
    """The one finer feeling to go with the combined emotion, or None."""
    if not emotion:
        return None
    for source, names in (("words", words), ("model", model)):
        own = [n for n in names if FAMILY[n][0] == emotion]
        fits = own or [n for n in names if emotion in FAMILY[n] and (source == "words" or emotion != "neutral")]
        if fits:
            return {"name": fits[0], "family": FAMILY[fits[0]][0], "source": source}
    if face_surprise >= FACE_SURPRISE and emotion in FAMILY["surprised"]:
        return {"name": "surprised", "family": "neutral", "source": "face"}
    return None
