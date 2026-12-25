"""Small talk, remembered details, light humour and proportionate health
replies for the local planner (ml/responses.py).

What this adds
--------------
* Casual participation: "I watched Inception last night" gets a reply about
  the film, not "How are you feeling about it?". Everyday activities (films,
  food, tea, books, music, games, weather, going out, relaxing at home) are
  recognised in English, Roman Urdu and Urdu script. A short follow-up such as
  "haha yeah the ending confused me" stays on the activity from the previous
  user turn.
* Remembered details: "I ordered biryani" ... "it's here finally!" is
  answered with "Finally! Enjoy your biryani." The item comes from the user's
  own earlier turn; nothing is assumed when there is none.
* Jokes on request, short and clean.
* Health: everyday symptoms (headache, fever, cold, stomach ache) get simple
  self-care and when to see a doctor; urgent symptoms (ml/conversation_intent
  MEDICAL_URGENT_*) get a clear "get medical help now". Nothing is diagnosed
  and no symptom the user did not mention is added.
* Unclear speech: when the transcript is unreliable, ECHON asks the user to
  repeat instead of answering words it may have misheard.

Most replies here do not end with a question; a question is used where it
moves the chat forward.
"""

import re

from ml.urdu_text import normalize_urdu

# Activity -> (English/Roman pattern, Urdu-script pattern). Order matters:
# the first match wins ("watching a cricket match" is a game, not a film).
ACTIVITIES = (
    ("game", r"\b(?:cricket|football|match|ludo|chess|pubg|fifa|video ?games?|gaming|played? (?:a )?games?|khel\w*)\b",
     r"کرکٹ|فٹبال|میچ|لڈو|گیم|کھیل"),
    ("movie", r"\b(?:movies?|films?|series|season|episode|netflix|cinema|drama|anime|show|tv)\b"
              r"|(?<!\bmy )(?<!\ba )(?<!\bthe )\bwatch(?:ed|ing)?\b(?! out)",
     r"فلم|ڈرامہ|ڈرامے|سیریز|سینما"),
    ("tea", r"\b(?:tea|coffee|chai|chaye|cha)\b", r"چائے|کافی"),
    ("food", r"\b(?:biryani|pizza|burgers?|food|dinner|lunch|breakfast|cook(?:ed|ing)?|bak(?:ed|ing)|ate|eating"
             r"|khana|khaya|pakor\w*|samos\w*|nihari|karahi|daal|roti|ice ?cream|cake)\b",
     r"کھانا|بریانی|پیزا|نہاری|کڑاہی|دال|روٹی|پکوڑ|سموس|آئس کریم|کیک"),
    ("reading", r"\b(?:books?|reading|novel|read)\b|\bkitab\w*", r"کتاب|ناول|پڑھ رہ"),
    ("music", r"\b(?:music|songs?|playlist|singing|gaan[ae]|listening to)\b", r"گانا|گانے|موسیقی"),
    ("weather", r"\b(?:weather|rain(?:ing|y)?|sunny|cloudy|windy|mausam|barish|baarish|garmi|sardi|thand)\b",
     r"موسم|بارش|گرمی|سردی|ٹھنڈ"),
    ("outing", r"\b(?:market|mall|shopping|park|walk|bazaa?r|went out|drive|long drive|trip|beach)\b",
     r"بازار|شاپنگ|سیر|پارک|واک"),
    ("chill", r"\b(?:chill(?:ing)?|relax(?:ing)?|nothing much|lazy day|lazing|resting|at home|(?:came|got|back) home"
              r"|ghar (?:pe|par|mein)|ghar (?:aa|aya|aayi|pohanch)\w*)\b",
     r"آرام|گھر پر|گھر میں"),
)
_ACTIVITY_PATTERNS = [(name, re.compile(en, re.IGNORECASE), re.compile(ur)) for name, en, ur in ACTIVITIES]
LAUGHTER = re.compile(r"\b(?:ha(?:ha)+|he(?:he)+|lol|lmao|rofl)\b|😂|🤣|😄", re.IGNORECASE)
FOLLOWUP_WORDS = 14

# Things a user waits for, with the form used in each script.
ITEMS = (
    ("biryani", r"\bbiryani\b", r"بریانی", {"en": "biryani", "roman": "biryani", "urdu": "بریانی"}),
    ("pizza", r"\bpizza\b", r"پیزا", {"en": "pizza", "roman": "pizza", "urdu": "پیزا"}),
    ("burger", r"\bburgers?\b", r"برگر", {"en": "burger", "roman": "burger", "urdu": "برگر"}),
    ("food", r"\b(?:food|khana|dinner|lunch)\b", r"کھانا", {"en": "food", "roman": "khana", "urdu": "کھانا"}),
    ("parcel", r"\b(?:parcel|package|delivery|order)\b", r"پارسل|آرڈر",
     {"en": "parcel", "roman": "parcel", "urdu": "پارسل"}),
)
_ITEM_PATTERNS = [(name, re.compile(en, re.IGNORECASE), re.compile(ur), forms) for name, en, ur, forms in ITEMS]
WAITING = re.compile(r"\b(?:waiting|wait for|ordered|order kiya|intezar|intizar|on (?:its|the) way|coming)\b"
                     r"|انتظار|آرڈر کیا|آ رہا|آ رہی", re.IGNORECASE)
ARRIVED = re.compile(r"\b(?:it'?s here|it is here|(?:has |just )?arrived|finally here"
                     r"|(?:it|food|order|parcel|delivery|biryani|pizza|burger|khana) (?:has )?(?:came|come)"
                     r"|aa? ?gaya|aa? ?gayi|aagaya|aagayi|pohanch gay\w*|pahunch gay\w*)\b"
                     r"|آ گیا|آ گئی|آگیا|آگئی|پہنچ گیا|پہنچ گئی", re.IGNORECASE)

# Everyday symptoms -> phrase key. Urgent ones are handled first, elsewhere.
SYMPTOMS = (
    ("headache", r"\b(?:headache|head (?:is )?(?:hurt|pain|ach)\w*|migraine|sar (?:mein|me|main) dard|sar dard)\b",
     r"سر (?:میں )?درد"),
    ("fever", r"\b(?:fever|temperature|bukhar|bukhaar)\b", r"بخار"),
    ("cold", r"\b(?:cold|cough|flu|sore throat|runny nose|zukaam|zukam|khansi|nazla)\b", r"زکام|کھانسی|نزلہ|گلا خراب"),
    ("stomach", r"\b(?:stomach ?ache|stomach (?:hurts|pain|is upset)|upset stomach|pait (?:mein|me) dard|pet (?:mein|me) dard)\b",
     r"پیٹ (?:میں )?درد"),
)
_SYMPTOM_PATTERNS = [(name, re.compile(en, re.IGNORECASE), re.compile(ur)) for name, en, ur in SYMPTOMS]


def _forms(text):
    text = text or ""
    return text.lower(), normalize_urdu(text)


def detect_activity(text: str) -> str | None:
    lowered, urdu = _forms(text)
    for name, en, ur in _ACTIVITY_PATTERNS:
        if en.search(lowered) or ur.search(urdu):
            return name
    return None


def detect_symptom(text: str) -> str | None:
    lowered, urdu = _forms(text)
    for name, en, ur in _SYMPTOM_PATTERNS:
        if en.search(lowered) or ur.search(urdu):
            return name
    return None


def is_laughing(text: str) -> bool:
    return bool(LAUGHTER.search(text or ""))


def previous_user_activity(history: list[dict] | None) -> str | None:
    """The activity of the latest earlier user turn, if it had one."""
    for turn in reversed((history or [])[-2:]):
        activity = detect_activity(turn.get("text") or "")
        if activity:
            return activity
    return None


def waiting_for(text: str) -> tuple[bool, dict | None] | None:
    """(True, item forms) when the user says they are still waiting for
    something ("I ordered biryani, waiting for it"); None otherwise."""
    lowered, urdu = _forms(text)
    if not (WAITING.search(lowered) or WAITING.search(urdu)) or ARRIVED.search(lowered) or ARRIVED.search(urdu):
        return None
    for _, en, ur, forms in _ITEM_PATTERNS:
        if en.search(lowered) or ur.search(urdu):
            return True, forms
    return True, None


def awaited_item(text: str, history: list[dict] | None) -> tuple[bool, dict | None] | None:
    """(arrived, item forms) when this message says something the user was
    waiting for has arrived. item is None when the earlier turn named nothing
    we recognise; the whole result is None when no earlier turn was waiting."""
    lowered, urdu = _forms(text)
    if not ARRIVED.search(lowered) and not ARRIVED.search(urdu):
        return None
    for turn in reversed((history or [])[-4:]):
        earlier = turn.get("text") or ""
        e_lower, e_urdu = _forms(earlier)
        if not (WAITING.search(e_lower) or WAITING.search(e_urdu)):
            continue
        for _, en, ur, forms in _ITEM_PATTERNS:
            if en.search(e_lower) or ur.search(e_urdu):
                return True, forms
        return True, None
    return None


SMALL_TALK_PHRASES = {
    "english": {
        "casual": {
            "movie": ["Ooh, nice pick! A good film can make the whole evening.",
                      "A movie night sounds perfect. I love a good story.",
                      "Nice pick! Films like that are great for switching your brain off, or completely on."],
            "food": ["Ooh, that sounds delicious.", "Good food fixes a lot of things."],
            "tea": ["A good cup of tea makes everything better.", "Chai time is the best time."],
            "reading": ["Love that. What's the book about?", "A good book is the best kind of company."],
            "music": ["Nice, music makes any day better. What have you been listening to?",
                      "Good music on, world off. Sounds great."],
            "game": ["Ooh, did you win?", "Nothing beats a good game. Who were you playing with?"],
            "weather": ["Nice weather really changes the whole mood of a day.",
                        "Weather like that is perfect for a cup of chai."],
            "outing": ["Getting out of the house is always nice. Did you pick up anything fun?",
                       "Sounds like a nice little outing."],
            "chill": ["Honestly, a slow, lazy day sounds pretty great.", "Sounds like a nice, easy day. You've earned it."],
            "generic": ["Nice! What else is going on today?", "Oh, nice. Tell me more!",
                        "Sounds good to me.", "Ha, fair enough. What's next on your plan for today?"],
        },
        "casual_followup": {
            "movie": ["Haha, some films really mess with your head. Would you watch it again?",
                      "Ha, those are the ones you keep thinking about afterwards."],
            "food": ["Haha, that's the best part. Food really is happiness."],
            "game": ["Haha, that's what makes it fun."],
            "generic": ["Haha, fair enough!", "Ha, I like that."],
        },
        "joke": ["Okay, here's one: why did the scarecrow win an award? Because he was outstanding in his field.",
                 "Why don't eggs tell jokes? They'd crack each other up.",
                 "I told my laptop I needed a break. Now it keeps going to sleep on me.",
                 "Someone asked their friend how the exam went. \"The paper was easy. The questions were hard.\"",
                 "Doctor said, cut down to one cup of tea a day. So he bought a bigger cup.",
                 "When does the power come back during load-shedding? The second you finally find the candles.",
                 "Mum: what have you been doing on that phone for so long? Kid: waiting for the battery to die."],
        "arrival_item": ["Finally! Enjoy your {topic}.", "Yay, the {topic} is here! Enjoy every bite."],
        "waiting_item": ["Ooh, {topic}! Hope it gets there soon, the waiting is the hardest part.", "Good choice. Hopefully the {topic} is on its way fast."],
        "waiting_plain": ["Hope it gets there soon. Waiting is the hardest part!"],
        "arrival_plain": ["Finally! Enjoy it.", "Yay, it's here at last!"],
        "symptom": {
            "headache": ["Ugh, headaches are no fun. Some water, a break from screens and a little rest often help. "
                         "If it's very bad or keeps coming back, it's worth seeing a doctor."],
            "fever": ["Sorry you've got a fever. Rest and plenty of fluids help. If it's very high or lasts more "
                      "than a couple of days, please see a doctor."],
            "cold": ["Colds are so annoying. Warm drinks and rest usually help. If you're struggling to breathe or "
                     "it isn't getting better, see a doctor."],
            "stomach": ["Sorry about your stomach. Small sips of water and something light to eat can help. If the pain "
                        "is severe or doesn't settle, please see a doctor."],
        },
        "medical_urgent": ["That could be serious, so please get medical help right now: call emergency services "
                           "(1122 in Pakistan) or ask someone to take you to the nearest emergency department. "
                           "Is anyone with you?"],
        "clarify_transcript": ["Sorry, I didn't catch that clearly. Could you say it again, or type it?",
                               "I'm not sure I heard that right. Could you repeat it?"],
    },
    "urdu": {
        "casual": {
            "movie": ["واہ، اچھی فلم تو پوری شام بنا دیتی ہے۔", "فلم دیکھنے کا اپنا ہی مزہ ہے۔"],
            "food": ["واہ، مزے کا لگ رہا ہے!", "اچھا کھانا تو آدھی پریشانیاں ختم کر دیتا ہے۔"],
            "tea": ["چائے کے ساتھ تو ہر بات اچھی لگتی ہے۔", "چائے کا وقت تو سب سے اچھا وقت ہوتا ہے۔"],
            "reading": ["بہت خوب، کتاب کس بارے میں ہے؟", "اچھی کتاب سے بہتر ساتھی کوئی نہیں۔"],
            "music": ["واہ، گانے سن کر تو دن ہی بدل جاتا ہے۔ آج کل کیا سن رہے ہیں؟"],
            "game": ["واہ، جیتے یا نہیں؟", "اچھے میچ کا تو مزہ ہی الگ ہے۔"],
            "weather": ["اچھا موسم تو پورے دن کا موڈ بدل دیتا ہے۔", "ایسے موسم میں تو چائے بنتی ہے۔"],
            "outing": ["باہر نکلنا ہمیشہ اچھا لگتا ہے۔ کچھ اچھا لیا؟"],
            "chill": ["آرام والا دن تو بہت اچھا لگتا ہے۔", "سکون والا دن، بہت خوب۔"],
            "generic": ["اچھا، بہت خوب! آج اور کیا ہو رہا ہے؟", "واہ، اور سنائیں!", "اچھا لگا سن کر۔"],
        },
        "casual_followup": {
            "movie": ["ہاہا، کچھ فلمیں تو دماغ گھما دیتی ہیں۔ دوبارہ دیکھیں گے؟"],
            "food": ["ہاہا، یہی تو اصل مزہ ہے۔ اچھا کھانا ہی خوشی ہے۔"],
            "game": ["ہاہا، یہی تو کھیل کا مزہ ہے۔"],
            "generic": ["ہاہا، بالکل!", "ہاہا، یہ اچھا ہے۔"],
        },
        "joke": ["ایک لطیفہ سنیں: استاد نے پوچھا، بتاؤ سب سے زیادہ برف کہاں پڑتی ہے؟ شاگرد بولا، سر، زمین پر!",
                 "ڈاکٹر نے پوچھا، آپ روز ورزش کرتے ہیں؟ مریض بولا، جی، روز سوچتا ہوں کہ کل سے شروع کروں گا۔",
                 "ایک دوست نے پوچھا، پیپر کیسا ہوا؟ دوسرا بولا، پیپر تو آسان تھا، بس سوال مشکل تھے۔",
                 "ڈاکٹر نے کہا، چائے دن میں صرف ایک کپ۔ مریض نے بات مان لی اور بڑا کپ خرید لایا۔",
                 "لوڈ شیڈنگ میں بجلی کب واپس آتی ہے؟ ٹھیک اسی وقت جب موم بتی مل جائے۔",
                 "کسی نے رکشے والے سے پوچھا، میٹر ہے؟ وہ بولا، جی ہاں، پورا دو میٹر لمبا رکشہ ہے!",
                 "امی نے پوچھا، اتنی دیر سے فون پر کیا کر رہے ہو؟ بیٹا بولا، بیٹری ختم ہونے کا انتظار۔"],
        "arrival_item": ["آخرکار! مزے سے {topic} کھائیں۔"],
        "waiting_item": ["واہ، {topic}! امید ہے جلدی پہنچ جائے، انتظار ہی سب سے مشکل ہوتا ہے۔"],
        "waiting_plain": ["امید ہے جلدی پہنچ جائے، انتظار ہی سب سے مشکل ہوتا ہے۔"],
        "arrival_plain": ["آخرکار آ گیا! مزے کریں۔"],
        "symptom": {
            "headache": ["سر درد واقعی تنگ کرتا ہے۔ پانی پئیں، اسکرین سے تھوڑا وقفہ لیں اور آرام کریں۔ اگر درد بہت زیادہ ہو یا بار بار ہو تو ڈاکٹر کو ضرور دکھائیں۔"],
            "fever": ["بخار کا سن کر افسوس ہوا۔ آرام کریں اور پانی زیادہ پئیں۔ اگر بخار بہت تیز ہو یا دو تین دن سے زیادہ رہے تو ڈاکٹر کو دکھائیں۔"],
            "cold": ["زکام واقعی تنگ کرتا ہے۔ گرم چیزیں پئیں اور آرام کریں۔ اگر سانس لینے میں مشکل ہو یا طبیعت بہتر نہ ہو تو ڈاکٹر کو دکھائیں۔"],
            "stomach": ["پیٹ درد کا سن کر افسوس ہوا۔ تھوڑا تھوڑا پانی پئیں اور ہلکی چیز کھائیں۔ اگر درد شدید ہو یا ٹھیک نہ ہو تو ڈاکٹر کو دکھائیں۔"],
        },
        "medical_urgent": ["یہ سنجیدہ ہو سکتا ہے، اس لیے ابھی فوراً طبی مدد لیں: 1122 پر کال کریں یا کسی سے کہیں کہ آپ کو قریبی ایمرجنسی لے جائے۔ کیا کوئی آپ کے پاس ہے؟"],
        "clarify_transcript": ["معاف کیجیے، مجھے آپ کی بات صاف سمجھ نہیں آئی۔ کیا آپ دوبارہ کہہ سکتے ہیں یا لکھ دیں؟"],
    },
    "roman_urdu": {
        "casual": {
            "movie": ["Wah, achi film to poori shaam bana deti hai.", "Film dekhne ka apna hi maza hai."],
            "food": ["Wah, mazay ka lag raha hai!", "Acha khana to aadhi pareshaniyan khatam kar deta hai."],
            "tea": ["Chai ke saath to har baat achi lagti hai.", "Chai ka waqt to sab se acha waqt hota hai."],
            "reading": ["Bohat khoob, kitab kis baare mein hai?", "Achi kitab se behtar saathi koi nahi."],
            "music": ["Wah, gaane sun kar to din hi badal jata hai. Aaj kal kya sun rahe hain?"],
            "game": ["Wah, jeete ya nahi?", "Achay match ka to maza hi alag hai."],
            "weather": ["Acha mausam to poore din ka mood badal deta hai.", "Aise mausam mein to chai banti hai."],
            "outing": ["Bahar nikalna hamesha acha lagta hai. Kuch acha liya?"],
            "chill": ["Aaram wala din to bohat acha lagta hai.", "Sukoon wala din, bohat khoob."],
            "generic": ["Acha, bohat khoob! Aaj aur kya ho raha hai?", "Wah, aur sunayein!", "Acha laga sun kar."],
        },
        "casual_followup": {
            "movie": ["Haha, kuch filmein to dimagh ghuma deti hain. Dobara dekhenge?"],
            "food": ["Haha, yehi to asal maza hai. Acha khana hi khushi hai."],
            "game": ["Haha, yehi to khel ka maza hai."],
            "generic": ["Haha, bilkul!", "Haha, yeh acha hai."],
        },
        "joke": ["Ek lateefa suniye: ustad ne poocha, batao sab se zyada barf kahan parti hai? Shagird bola, sir, zameen par!",
                 "Doctor ne poocha, aap roz exercise karte hain? Mareez bola, ji, roz sochta hoon ke kal se shuru karunga.",
                 "Ek dost ne poocha, paper kaisa hua? Doosra bola, paper to aasaan tha, bas sawaal mushkil thay.",
                 "Doctor ne kaha, chai din mein sirf ek cup. Mareez ne baat maan li aur bara cup khareed laya.",
                 "Load shedding mein bijli kab wapas aati hai? Theek usi waqt jab mombatti mil jaye.",
                 "Kisi ne rickshaw wale se poocha, meter hai? Woh bola, ji haan, poora do meter lamba rickshaw hai!",
                 "Ammi ne poocha, itni der se phone par kya kar rahe ho? Beta bola, battery khatam hone ka intezar."],
        "arrival_item": ["Aakhirkar! Mazay se {topic} khayein."],
        "waiting_item": ["Wah, {topic}! Umeed hai jaldi pohanch jaye, intezar hi sab se mushkil hota hai."],
        "waiting_plain": ["Umeed hai jaldi pohanch jaye, intezar hi sab se mushkil hota hai."],
        "arrival_plain": ["Aakhirkar aa gaya! Mazay karein."],
        "symptom": {
            "headache": ["Sar dard waqai tang karta hai. Paani piyen, screen se thora break lein aur aaram karein. Agar dard bohat zyada ho ya baar baar ho to doctor ko zaroor dikhayein."],
            "fever": ["Bukhar ka sun kar afsos hua. Aaram karein aur paani zyada piyen. Agar bukhar bohat tez ho ya do teen din se zyada rahe to doctor ko dikhayein."],
            "cold": ["Zukaam waqai tang karta hai. Garam cheezein piyen aur aaram karein. Agar saans lene mein mushkil ho ya tabiyat behtar na ho to doctor ko dikhayein."],
            "stomach": ["Pait dard ka sun kar afsos hua. Thora thora paani piyen aur halki cheez khayein. Agar dard shadeed ho ya theek na ho to doctor ko dikhayein."],
        },
        "medical_urgent": ["Yeh serious ho sakta hai, is liye abhi foran medical help lein: 1122 par call karein ya kisi se kahein ke aap ko qareebi emergency le jaye. Kya koi aap ke paas hai?"],
        "clarify_transcript": ["Maaf kijiye, mujhe aap ki baat saaf samajh nahi aayi. Kya aap dobara keh sakte hain ya likh dein?"],
    },
    "code_switched_roman": {
        "casual": {
            "movie": ["Nice, achi movie to poori evening bana deti hai.", "Movie night ka apna hi maza hai."],
            "food": ["Wah, delicious lag raha hai!", "Good food to aadhi problems solve kar deta hai."],
            "tea": ["Chai ke saath to sab kuch better lagta hai.", "Chai time is the best time."],
            "reading": ["Nice, book kis baare mein hai?", "Achi book se better company koi nahi."],
            "music": ["Nice, music se to mood hi change ho jata hai. Aaj kal kya sun rahe hain?"],
            "game": ["Nice, jeete ya nahi?", "Achay match ka to maza hi alag hai."],
            "weather": ["Acha weather to poore din ka mood change kar deta hai.", "Aise weather mein to chai banti hai."],
            "outing": ["Bahar nikalna hamesha acha lagta hai. Kuch acha liya?"],
            "chill": ["Relaxed din to bohat acha lagta hai.", "Chill day, bohat khoob."],
            "generic": ["Nice! Aaj aur kya ho raha hai?", "Oh nice, aur batayein!", "Sounds good."],
        },
        "casual_followup": {
            "movie": ["Haha, kuch movies to dimagh ghuma deti hain. Dobara dekhenge?"],
            "food": ["Haha, yehi to best part hai. Good food hi khushi hai."],
            "game": ["Haha, yehi to game ka maza hai."],
            "generic": ["Haha, fair enough!", "Haha, I like that."],
        },
        "joke": ["Ek joke suniye: teacher ne poocha, sab se zyada barf kahan parti hai? Student bola, sir, zameen par!",
                 "Doctor ne poocha, aap roz exercise karte hain? Patient bola, ji, roz sochta hoon ke kal se start karunga.",
                 "Ek dost ne poocha, exam kaisa gaya? Doosra bola, paper to easy tha, bas questions mushkil thay.",
                 "Doctor ne kaha, chai din mein sirf ek cup. Patient ne baat maan li aur bara cup khareed laya.",
                 "Load shedding mein light kab wapas aati hai? Exactly usi waqt jab candle mil jaye.",
                 "Kisi ne rickshaw wale se poocha, meter hai? Woh bola, yes, poora do meter lamba rickshaw hai!",
                 "Ammi ne poocha, itni der se phone par kya kar rahe ho? Beta bola, battery khatam hone ka wait."],
        "arrival_item": ["Finally! Mazay se {topic} enjoy karein."],
        "waiting_item": ["Ooh, {topic}! Hope jaldi aa jaye, waiting hi sab se mushkil part hai."],
        "waiting_plain": ["Hope jaldi aa jaye, waiting hi sab se mushkil part hai."],
        "arrival_plain": ["Finally aa gaya! Enjoy karein."],
        "symptom": {
            "headache": ["Headache waqai annoying hota hai. Paani piyen, screen se break lein aur rest karein. Agar dard bohat zyada ho ya baar baar ho to doctor ko zaroor dikhayein."],
            "fever": ["Fever ka sun kar afsos hua. Rest karein aur paani zyada piyen. Agar fever bohat high ho ya do teen din se zyada rahe to doctor ko dikhayein."],
            "cold": ["Cold waqai annoying hota hai. Warm drinks piyen aur rest karein. Agar saans lene mein mushkil ho ya better na ho to doctor ko dikhayein."],
            "stomach": ["Stomach pain ka sun kar afsos hua. Thora thora paani piyen aur light cheez khayein. Agar pain severe ho ya theek na ho to doctor ko dikhayein."],
        },
        "medical_urgent": ["Yeh serious ho sakta hai, please abhi foran medical help lein: 1122 par call karein ya kisi se kahein ke aap ko nearest emergency le jaye. Kya koi aap ke paas hai?"],
        "clarify_transcript": ["Sorry, mujhe aap ki baat clearly samajh nahi aayi. Kya aap dobara keh sakte hain ya type kar dein?"],
    },
    "code_switched": {
        "casual": {
            "movie": ["Nice، اچھی movie تو پوری evening بنا دیتی ہے۔", "Movie night کا اپنا ہی مزہ ہے۔"],
            "food": ["واہ، delicious لگ رہا ہے!", "Good food تو آدھی problems solve کر دیتا ہے۔"],
            "tea": ["چائے کے ساتھ تو سب کچھ better لگتا ہے۔", "Chai time is the best time۔"],
            "reading": ["Nice، book کس بارے میں ہے؟", "اچھی book سے better company کوئی نہیں۔"],
            "music": ["Nice، music سے تو mood ہی change ہو جاتا ہے۔ آج کل کیا سن رہے ہیں؟"],
            "game": ["Nice، جیتے یا نہیں؟", "اچھے match کا تو مزہ ہی الگ ہے۔"],
            "weather": ["اچھا weather تو پورے دن کا mood change کر دیتا ہے۔", "ایسے weather میں تو چائے بنتی ہے۔"],
            "outing": ["باہر نکلنا ہمیشہ اچھا لگتا ہے۔ کچھ اچھا لیا؟"],
            "chill": ["Relaxed دن تو بہت اچھا لگتا ہے۔", "Chill day، بہت خوب۔"],
            "generic": ["Nice! آج اور کیا ہو رہا ہے؟", "Oh nice، اور بتائیں!", "Sounds good۔"],
        },
        "casual_followup": {
            "movie": ["ہاہا، کچھ movies تو دماغ گھما دیتی ہیں۔ دوبارہ دیکھیں گے؟"],
            "food": ["ہاہا، یہی تو best part ہے۔ Good food ہی خوشی ہے۔"],
            "game": ["ہاہا، یہی تو game کا مزہ ہے۔"],
            "generic": ["ہاہا، fair enough!", "ہاہا، I like that۔"],
        },
        "joke": ["ایک joke سنیں: teacher نے پوچھا، سب سے زیادہ برف کہاں پڑتی ہے؟ Student بولا، sir، زمین پر!",
                 "Doctor نے پوچھا، آپ روز exercise کرتے ہیں؟ Patient بولا، جی، روز سوچتا ہوں کہ کل سے start کروں گا۔",
                 "ایک دوست نے پوچھا، exam کیسا گیا؟ دوسرا بولا، paper تو easy تھا، بس questions مشکل تھے۔",
                 "Doctor نے کہا، چائے دن میں صرف ایک cup۔ Patient نے بات مان لی اور بڑا cup خرید لایا۔",
                 "Load shedding میں light کب واپس آتی ہے؟ Exactly اسی وقت جب candle مل جائے۔",
                 "کسی نے rickshaw والے سے پوچھا، meter ہے؟ وہ بولا، yes، پورا دو meter لمبا rickshaw ہے!",
                 "امی نے پوچھا، اتنی دیر سے phone پر کیا کر رہے ہو؟ بیٹا بولا، battery ختم ہونے کا wait۔"],
        "arrival_item": ["Finally! مزے سے {topic} enjoy کریں۔"],
        "waiting_item": ["Ooh، {topic}! Hope جلدی آ جائے، waiting ہی سب سے مشکل part ہے۔"],
        "waiting_plain": ["Hope جلدی آ جائے، waiting ہی سب سے مشکل part ہے۔"],
        "arrival_plain": ["Finally آ گیا! Enjoy کریں۔"],
        "symptom": {
            "headache": ["Headache واقعی annoying ہوتا ہے۔ پانی پئیں، screen سے break لیں اور rest کریں۔ اگر درد بہت زیادہ ہو یا بار بار ہو تو doctor کو ضرور دکھائیں۔"],
            "fever": ["Fever کا سن کر افسوس ہوا۔ Rest کریں اور پانی زیادہ پئیں۔ اگر fever بہت high ہو یا دو تین دن سے زیادہ رہے تو doctor کو دکھائیں۔"],
            "cold": ["Cold واقعی annoying ہوتا ہے۔ Warm drinks پئیں اور rest کریں۔ اگر سانس لینے میں مشکل ہو یا better نہ ہو تو doctor کو دکھائیں۔"],
            "stomach": ["Stomach pain کا سن کر افسوس ہوا۔ تھوڑا تھوڑا پانی پئیں اور light چیز کھائیں۔ اگر pain severe ہو یا ٹھیک نہ ہو تو doctor کو دکھائیں۔"],
        },
        "medical_urgent": ["یہ serious ہو سکتا ہے، please ابھی فوراً medical help لیں: 1122 پر call کریں یا کسی سے کہیں کہ آپ کو nearest emergency لے جائے۔ کیا کوئی آپ کے پاس ہے؟"],
        "clarify_transcript": ["Sorry، مجھے آپ کی بات clearly سمجھ نہیں آئی۔ کیا آپ دوبارہ کہہ سکتے ہیں یا type کر دیں؟"],
    },
}
