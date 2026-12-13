"""Advice requests and curated, topic-specific advice for the local planner.

Two things live here:

ADVICE_PATTERNS  the phrases that make a message a request for advice. Both
                 ml/dialogue.py (dialogue act) and ml/responses.py (reply
                 intent) use this one list so they never disagree.
ADVICE           short practical advice for the situations students bring up
                 most often, in English, Urdu script and Roman Urdu. A request
                 that matches no entry gets the planner's general advice.

The advice is general, everyday guidance (what a sensible friend or a
university help page would say), not facts ECHON would need to look up, and
nothing medical beyond "see a doctor if it lasts". Technical how-to questions
(code, software errors) are recognised separately so they are not answered
with life advice; ECHON says it can't look those up.
"""

import re

from ml.urdu_text import normalize_urdu

ADVICE_PATTERNS = [
    # English
    r"\bwhat should i do\b", r"\bwhat do i do\b", r"\bshould i\b", r"\bany advice\b",
    r"\bhelp me decide\b", r"\bwhat can i do\b", r"\bhow (?:do|can|should) i\b", r"\bany tips\b",
    r"\bhelp me\b", r"^\W*how to (?!say|put it|explain|describe)", r"(?<!no )\btips (?:for|on|about)\b", r"\bany (?:suggestions?|recommendations?)\b",
    r"\b(?:recommend|suggest) (?:me |a |an |some |any )", r"\bgive me (?:some )?(?:advice|tips)\b",
    # Roman Urdu
    r"\bkya karu+n?\b", r"\bkya karoon\b", r"\bmashwar[ae]\b", r"\bkaise karu+n?\b", r"\bkya kar sak(?:ta|ti)\b",
    r"\bkya karna chahi(?:ye|e|ay)\b", r"\btips chahi(?:ye|e)\b", r"\b(?:tips|advice) (?:do|dein|dijiye|batao|batayein)\b",
    r"\bkya (?:likhu+n?|parhu+n?|padhu+n?|bolu+n?|kahu+n?)\b", r"\bkaise (?:likhu+n?|banau+n?|parhu+n?|padhu+n?)\b",
    r"\bkaun ?si\b.{0,30}\b(?:parhu+n?|padhu+n?|karu+n?|lu+n?|chunu+n?)\b",
    r"\bbata(?:o|yein|ein|en|iye) (?:ke |k |kay )?(?:kya|kaise|kaun)\b",
    # Urdu script
    "کیا کروں", "مشورہ", "مشورے", "کیسے کروں", "کیا کرنا چاہیے", "کیا کرنا چاہئے", "کیا لکھوں", "کیا پڑھوں",
    "کیسے لکھوں", "کیسے پڑھوں", "ٹپس", "تجاویز", r"کون سی?\s.{0,30}(?:پڑھوں|کروں|لوں|چنوں)",
    r"بتا(?:ئیں|یں|و|ئیے) کہ (?:کیا|کیسے|کون)", "بتا سکتے ہیں کہ", "بتا سکتی ہیں کہ",
]
_ADVICE_RE = [re.compile(pattern, re.IGNORECASE) for pattern in ADVICE_PATTERNS]

TECHNICAL = re.compile(
    r"\b(?:python|java|javascript|c\+\+|html|css|sql|code|coding|program|programming|function|compile|"
    r"compiler|error|bug|debug|install|library|numpy|pandas|excel formula|api)\b", re.IGNORECASE)


def is_advice_request(text: str) -> bool:
    """True when the message asks for advice (raw text or its normalised Urdu)."""
    forms = {(text or "").lower(), normalize_urdu(text or "").lower()}
    return any(pattern.search(form) for pattern in _ADVICE_RE for form in forms)


def is_technical(text: str) -> bool:
    return bool(TECHNICAL.search(text or ""))


# Order matters: the first entry that matches wins, so specific entries
# ("salary") come before broader ones ("interview"), and "sleep" comes before
# "study" so a "sleep schedule" is not read as a study schedule.
ADVICE = [
    {
        "key": "sleep",
        "latin": ["sleep", "sleeping", "insomnia", "neend", "nind", "so nahi", "so nhi"],
        "urdu": ["نیند", "سو نہیں", "سونا"],
        "english": ["A few things help most people sleep better: wake up at the same time every day, even after a "
                    "bad night; put screens away for the last half hour; avoid tea, coffee and energy drinks after "
                    "the afternoon; and if you're awake for more than about 20 minutes, get up and do something "
                    "calm until you feel sleepy. If it goes on for weeks, it's worth seeing a doctor. Which of "
                    "these feels hardest for you?"],
        "urdu_script": ["زیادہ تر لوگوں کو ان باتوں سے بہتر نیند آتی ہے: روز ایک ہی وقت پر اٹھیں، چاہے رات خراب گزری ہو؛ "
                        "سونے سے آدھا گھنٹہ پہلے فون اور اسکرین رکھ دیں؛ دوپہر کے بعد چائے، کافی اور انرجی ڈرنک سے بچیں؛ اور "
                        "اگر بیس منٹ تک نیند نہ آئے تو اٹھ کر کوئی پرسکون کام کریں جب تک نیند نہ آنے لگے۔ اگر یہ ہفتوں چلے تو "
                        "ڈاکٹر کو دکھانا بہتر ہے۔ ان میں سے سب سے مشکل کیا لگتا ہے؟"],
        "roman": ["Zyada tar logon ko in baaton se behtar neend aati hai: roz ek hi waqt par uthein, chahe raat "
                  "kharab guzri ho; sone se aadha ghanta pehle phone rakh dein; dopahar ke baad chai, coffee aur "
                  "energy drink se bachein; aur agar bees minute tak neend na aaye to uth kar koi pursukoon kaam "
                  "karein. Agar yeh hafton chale to doctor ko dikhana behtar hai. In mein se sab se mushkil kya lagta hai?"],
    },
    {
        "key": "presentation",
        "latin": ["presentation", "presenting", "speech", "public speaking", "viva", "present in front"],
        "urdu": ["پریزنٹیشن", "تقریر"],
        "english": ["For presentation nerves: rehearse it out loud two or three times, ideally once in front of "
                    "someone; know your first 30 seconds by heart, because the start is the hardest part; keep short "
                    "notes with key points rather than full sentences; and just before you begin, breathe in for 4 "
                    "and out for 6 a few times. A bit of nervousness usually helps you stay sharp. Which part worries "
                    "you most?"],
        "urdu_script": ["پریزنٹیشن کی گھبراہٹ کے لیے: اسے دو تین بار بول کر دہرائیں، ہو سکے تو ایک بار کسی کے سامنے؛ پہلے تیس "
                        "سیکنڈ زبانی یاد کر لیں کیونکہ شروع کرنا سب سے مشکل ہوتا ہے؛ پورے جملوں کے بجائے اہم نکات لکھ لیں؛ اور "
                        "شروع کرنے سے پہلے چند بار چار تک سانس اندر اور چھ تک باہر لیں۔ تھوڑی گھبراہٹ اکثر چوکنا رکھتی ہے۔ "
                        "سب سے زیادہ فکر کس حصے کی ہے؟"],
        "roman": ["Presentation ki ghabrahat ke liye: ise do teen baar bol kar dohrayein, ho sake to ek baar kisi ke "
                  "saamne; pehle tees second zabani yaad kar lein kyun ke shuru karna sab se mushkil hota hai; poore "
                  "jumlon ke bajaye ahem nukaat likh lein; aur shuru karne se pehle chand baar chaar tak saans andar "
                  "aur chhe tak bahar lein. Thori ghabrahat aksar chaukanna rakhti hai. Sab se zyada fikr kis hisse ki hai?"],
    },
    {
        "key": "deadlines",
        "latin": ["assignment", "assignments", "deadline", "deadlines", "due", "submission", "submissions"],
        "urdu": ["اسائنمنٹ", "ڈیڈ لائن"],
        "english": ["When two things are due, start with the one due first; if they're due together, start with the "
                    "one worth more marks or the one you understand least, since that's the one that can surprise you. "
                    "Then break it into pieces you can finish in 25–30 minutes and start with the smallest one today. "
                    "Which one is due first?"],
        "urdu_script": ["جب دو کام جمع کرانے ہوں تو پہلے وہ شروع کریں جس کی تاریخ پہلے ہے؛ اگر دونوں ایک ساتھ ہیں تو وہ جس کے نمبر "
                        "زیادہ ہیں یا جو کم سمجھ آ رہا ہے، کیونکہ وہی زیادہ وقت لے سکتا ہے۔ پھر اسے پچیس تیس منٹ کے ٹکڑوں "
                        "میں بانٹ لیں اور آج سب سے چھوٹے ٹکڑے سے شروع کریں۔ کون سا پہلے جمع کرانا ہے؟"],
        "roman": ["Jab do kaam jama karane hon to pehle woh shuru karein jis ki deadline pehle hai; agar dono ek saath "
                  "hain to woh jis ke number zyada hain ya jo kam samajh aa raha hai, kyun ke wohi zyada waqt le sakta "
                  "hai. Phir use pachees tees minute ke tukdon mein baant lein aur aaj sab se chhote tukde se shuru "
                  "karein. Kaun sa pehle jama karana hai?"],
    },
    {
        "key": "study",
        "latin": ["study", "studying", "timetable", "time table", "schedule", "revision", "revise", "focus",
                  "concentrate", "exam", "exams", "padhai", "parhai", "imtihan", "imtehan"],
        "urdu": ["پڑھائی", "امتحان", "ٹائم ٹیبل"],
        "english": ["A simple study plan: list your subjects with their exam or deadline dates; give the nearest and "
                    "hardest ones the most slots; study in 45–50 minute blocks with 10-minute breaks, putting the "
                    "hardest subject when you're most alert; keep your phone in another room during a block; and leave "
                    "one free slot a day to catch up. How many subjects are you fitting in, and by when?"],
        "urdu_script": ["ایک آسان پڑھائی کا منصوبہ: اپنے مضامین ان کی امتحان یا جمع کرانے کی تاریخوں کے ساتھ لکھ لیں؛ جو قریب اور "
                        "مشکل ہیں انہیں زیادہ وقت دیں؛ پینتالیس پچاس منٹ پڑھیں اور دس منٹ وقفہ کریں، اور مشکل مضمون اس وقت "
                        "رکھیں جب آپ سب سے زیادہ تازہ دم ہوں؛ پڑھتے وقت فون دوسرے کمرے میں رکھیں؛ اور روز ایک خالی وقت پیچھے "
                        "رہ جانے والے کام کے لیے رکھیں۔ کتنے مضامین ہیں اور کب تک؟"],
        "roman": ["Ek asaan parhai ka plan: apne subjects un ki exam ya deadline ki tareekhon ke saath likh lein; jo "
                  "qareeb aur mushkil hain unhein zyada waqt dein; paintalees pachaas minute parhein aur das minute "
                  "break karein, aur mushkil subject us waqt rakhein jab aap sab se fresh hon; parhte waqt phone "
                  "doosre kamre mein rakhein; aur roz ek khaali waqt peeche reh jane wale kaam ke liye rakhein. Kitne "
                  "subjects hain aur kab tak?"],
    },
    {
        "key": "salary",
        "latin": ["salary", "pay", "package", "tankhwah", "tankhuwah", "tankhah"],
        "urdu": ["تنخواہ"],
        "english": ["If they ask about salary: look up the usual range for that role and city beforehand, then give a "
                    "range rather than one number, with the bottom of it still something you'd accept. It's also fine "
                    "to say you'd like to understand the role better first and ask what range they have in mind. Do "
                    "you know roughly what that role usually pays?"],
        "urdu_script": ["اگر تنخواہ کا پوچھیں تو: پہلے سے اس عہدے اور شہر کی عام تنخواہ معلوم کر لیں، پھر ایک عدد کے بجائے ایک حد "
                        "بتائیں جس کا کم سے کم حصہ بھی آپ کو قبول ہو۔ یہ کہنا بھی ٹھیک ہے کہ آپ پہلے کام کو بہتر سمجھنا چاہتے "
                        "ہیں، اور ان سے پوچھ لیں کہ ان کے ذہن میں کتنی ہے۔ کیا آپ کو اندازہ ہے کہ اس کام کی عام تنخواہ کتنی ہوتی ہے؟"],
        "roman": ["Agar salary ka poochein to: pehle se us job aur sheher ki aam salary maloom kar lein, phir ek number "
                  "ke bajaye ek range batayein jis ka kam se kam hissa bhi aap ko qabool ho. Yeh kehna bhi theek hai ke "
                  "aap pehle kaam ko behtar samajhna chahte hain, aur un se pooch lein ke un ke zehan mein kitni hai. "
                  "Kya aap ko andaza hai ke is kaam ki aam salary kitni hoti hai?"],
    },
    {
        "key": "interview",
        "latin": ["interview", "interviews"],
        "urdu": ["انٹرویو"],
        "english": ["For an interview: read up on the company and the role so you can say why you want it; prepare "
                    "three short stories about things you did (the situation, what you did, and the result) since "
                    "they answer most questions; practise 'tell me about yourself' out loud; and have two questions "
                    "ready to ask them at the end. What kind of role is it for?"],
        "urdu_script": ["انٹرویو کے لیے: کمپنی اور عہدے کے بارے میں پڑھ لیں تاکہ بتا سکیں کہ یہ کام کیوں چاہتے ہیں؛ اپنے کیے ہوئے "
                        "تین کاموں کی مختصر کہانیاں تیار کریں (کیا صورتحال تھی، آپ نے کیا کیا، اور نتیجہ کیا نکلا)، یہ زیادہ تر "
                        "سوالوں کا جواب بن جاتی ہیں؛ 'اپنے بارے میں بتائیں' کو بول کر مشق کریں؛ اور آخر میں پوچھنے کے لیے دو سوال "
                        "تیار رکھیں۔ یہ کس طرح کی نوکری ہے؟"],
        "roman": ["Interview ke liye: company aur job ke baare mein parh lein taake bata sakein ke yeh kaam kyun chahte "
                  "hain; apne kiye hue teen kaamon ki mukhtasar kahaniyan tayyar karein (kya surat-e-haal thi, aap ne "
                  "kya kiya, aur nateeja kya nikla), yeh zyada tar sawalon ka jawab ban jati hain; 'apne baare mein "
                  "batayein' ko bol kar practice karein; aur aakhir mein poochne ke liye do sawal tayyar rakhein. Yeh "
                  "kis tarah ki job hai?"],
    },
    {
        "key": "cv",
        "latin": ["cv", "resume", "résumé", "cover letter"],
        "urdu": ["سی وی"],
        "english": ["For a CV: keep it to one page if you're a student or new graduate; put your contact details, "
                    "education, then projects and experience; for each one write what you did and what came of it, "
                    "starting with an action word ('built', 'led', 'analysed'); add a short skills list; and adjust it "
                    "a little for each job so the most relevant things come first. What is it for: a job, an "
                    "internship, or a scholarship?"],
        "urdu_script": ["سی وی کے لیے: اگر آپ طالب علم یا نئے گریجویٹ ہیں تو اسے ایک صفحے کا رکھیں؛ اوپر رابطے کی معلومات، پھر "
                        "تعلیم، پھر پروجیکٹ اور تجربہ؛ ہر ایک کے ساتھ لکھیں کہ آپ نے کیا کیا اور اس کا نتیجہ کیا نکلا؛ ایک مختصر "
                        "مہارتوں کی فہرست شامل کریں؛ اور ہر نوکری کے لیے تھوڑا بدل لیں تاکہ سب سے متعلقہ چیزیں پہلے آئیں۔ "
                        "یہ کس کے لیے ہے: نوکری، انٹرن شپ یا اسکالرشپ؟"],
        "roman": ["CV ke liye: agar aap student ya naye graduate hain to ise ek safhe ka rakhein; upar contact details, "
                  "phir taleem, phir projects aur tajurba; har ek ke saath likhein ke aap ne kya kiya aur us ka nateeja "
                  "kya nikla; ek mukhtasar skills ki list shamil karein; aur har job ke liye thora badal lein taake sab "
                  "se mutaliqa cheezein pehle aayein. Yeh kis ke liye hai: job, internship ya scholarship?"],
    },
    {
        "key": "no_reply",
        "latin": ["supervisor", "advisor", "adviser", "professor", "never replies", "not replying", "doesn't reply",
                  "does not reply", "no reply", "jawab nahi"],
        "urdu": ["جواب نہیں", "سپروائزر"],
        "english": ["When someone doesn't reply: send one short follow-up with a clear subject line and a single, "
                    "specific question they can answer quickly, and mention any deadline. If there's still nothing "
                    "after a few days, try office hours or catching them in person, and if it's holding up your work, "
                    "ask the course coordinator how to proceed. How long has it been since your last email?"],
        "urdu_script": ["جب کوئی جواب نہ دے: ایک مختصر یاد دہانی بھیجیں جس کا عنوان واضح ہو اور اس میں ایک ہی سیدھا سوال ہو جس کا "
                        "جواب جلدی دیا جا سکے، اور اگر کوئی آخری تاریخ ہے تو بتا دیں۔ اگر چند دن بعد بھی جواب نہ آئے تو ان کے "
                        "دفتر کے اوقات میں یا براہِ راست مل لیں، اور اگر کام رکا ہوا ہے تو کورس کوآرڈینیٹر سے پوچھ لیں۔ آخری ای میل "
                        "کو کتنے دن ہوئے ہیں؟"],
        "roman": ["Jab koi jawab na de: ek mukhtasar yaad-dehani bhejein jis ka subject wazeh ho aur us mein ek hi "
                  "seedha sawal ho jis ka jawab jaldi diya ja sake, aur agar koi deadline hai to bata dein. Agar chand "
                  "din baad bhi jawab na aaye to un ke office hours mein ya khud mil lein, aur agar kaam ruka hua hai to "
                  "course coordinator se pooch lein. Aakhri email ko kitne din hue hain?"],
    },
    {
        "key": "slow_computer",
        "latin": ["laptop", "computer", "pc"],
        "urdu": ["لیپ ٹاپ", "کمپیوٹر"],
        "english": ["For a slow laptop: restart it if it's been on for days; turn off apps that start automatically "
                    "(Task Manager → Startup on Windows); check the disk isn't almost full, since it slows down with "
                    "less than about 15% free; see in Task Manager what's using the most memory or CPU; and run a virus "
                    "scan. If it's still slow, more RAM or an SSD usually makes the biggest difference. Is it slow all "
                    "the time or only with certain programs?"],
        "urdu_script": ["سست laptop کے لیے: اگر کئی دن سے بند نہیں کیا تو ری اسٹارٹ کریں؛ خود بخود شروع ہونے والی ایپس بند کریں "
                        "(Windows میں Task Manager ← Startup)؛ دیکھیں کہ ڈسک تقریباً بھری ہوئی تو نہیں، پندرہ فیصد سے کم جگہ ہو "
                        "تو سست ہو جاتا ہے؛ Task Manager میں دیکھیں کہ کون سی چیز سب سے زیادہ memory یا CPU لے رہی ہے؛ اور "
                        "وائرس اسکین چلائیں۔ پھر بھی سست ہو تو زیادہ RAM یا SSD سے عموماً سب سے زیادہ فرق پڑتا ہے۔ کیا یہ ہر وقت "
                        "سست رہتا ہے یا صرف کچھ پروگراموں کے ساتھ؟"],
        "roman": ["Slow laptop ke liye: agar kai din se band nahi kiya to restart karein; khud-ba-khud shuru hone wali "
                  "apps band karein (Windows mein Task Manager → Startup); dekhein ke disk taqreeban bhari hui to nahi, "
                  "pandrah feesad se kam jagah ho to slow ho jata hai; Task Manager mein dekhein ke kaun si cheez sab se "
                  "zyada memory ya CPU le rahi hai; aur virus scan chalayein. Phir bhi slow ho to zyada RAM ya SSD se "
                  "aam tor par sab se zyada farq parta hai. Kya yeh har waqt slow rehta hai ya sirf kuch programs ke saath?"],
    },
    {
        "key": "family_comparison",
        "latin": ["compare", "compares", "comparing", "comparison", "parents", "ammi", "abbu", "walidain"],
        "urdu": ["والدین", "موازنہ", "امی", "ابو", "مقابلہ"],
        "english": ["Being compared hurts, and it usually says more about their worries than about your worth. If you "
                    "want to talk to them, pick a calm moment rather than right after it happens, and say how it "
                    "feels using 'I' ('I feel discouraged when…') instead of 'you always…'. It can also help to tell "
                    "them one thing you are working on, so they see your own progress. Is there one of them who "
                    "listens more easily?"],
        "urdu_script": ["کسی سے موازنہ ہونا تکلیف دیتا ہے، اور یہ اکثر آپ کی قدر سے زیادہ ان کی فکر کو ظاہر کرتا ہے۔ اگر آپ بات کرنا "
                        "چاہیں تو فوراً بعد نہیں بلکہ کسی پرسکون وقت پر کریں، اور 'آپ ہمیشہ…' کے بجائے بتائیں کہ آپ کو کیسا لگتا "
                        "ہے ('مجھے مایوسی ہوتی ہے جب…')۔ انہیں کوئی ایک چیز بتانا بھی مددگار ہو سکتا ہے جس پر آپ کام کر رہے ہیں، تاکہ "
                        "وہ آپ کی اپنی ترقی دیکھیں۔ کیا ان میں سے کوئی ایک زیادہ آسانی سے سنتا ہے؟"],
        "roman": ["Kisi se muqabla hona takleef deta hai, aur yeh aksar aap ki qadar se zyada un ki fikr ko zahir karta "
                  "hai. Agar aap baat karna chahein to foran baad nahi balke kisi pursukoon waqt par karein, aur 'aap "
                  "hamesha…' ke bajaye batayein ke aap ko kaisa lagta hai ('mujhe mayoosi hoti hai jab…'). Unhein koi "
                  "ek cheez batana bhi madadgar ho sakta hai jis par aap kaam kar rahe hain, taake woh aap ki apni "
                  "taraqqi dekhein. Kya un mein se koi ek zyada asaani se sunta hai?"],
    },
    {
        "key": "reading",
        "latin": ["book", "books", "kitab", "kitaab", "novel", "read"],
        "urdu": ["کتاب", "کتابیں", "ناول"],
        "english": ["Happy to help you pick. It depends on what you want from it: something to relax with (a novel or "
                    "short stories), something to learn from (a subject or skill), or something motivating (a "
                    "biography). Which of those, and do you prefer English or Urdu?"],
        "urdu_script": ["چننے میں ضرور مدد کرتا ہوں۔ یہ اس پر منحصر ہے کہ آپ کیا چاہتے ہیں: آرام کے لیے کچھ (ناول یا افسانے)، کچھ "
                        "سیکھنے کے لیے (کوئی مضمون یا ہنر)، یا حوصلہ دینے والی (کوئی سوانح عمری)۔ ان میں سے کیا، اور آپ اردو "
                        "پسند کرتے ہیں یا انگریزی؟"],
        "roman": ["Chunne mein zaroor madad karta hoon. Yeh is par munhasir hai ke aap kya chahte hain: aaraam ke liye "
                  "kuch (novel ya afsane), kuch seekhne ke liye (koi mazmoon ya hunar), ya hausla dene wali (koi "
                  "sawaneh umri). In mein se kya, aur aap Urdu pasand karte hain ya English?"],
    },
]

# Reply languages without their own text use the closest one: a mixed
# message gets the advice in the script it was mostly written in.
LANGUAGE_FIELD = {"english": "english", "urdu": "urdu_script", "code_switched": "urdu_script",
                  "roman_urdu": "roman", "code_switched_roman": "roman"}
_BY_KEY = {entry["key"]: entry for entry in ADVICE}
_LATIN_RE = {entry["key"]: re.compile(r"\b(?:" + "|".join(re.escape(word) for word in entry["latin"]) + r")\b",
                                      re.IGNORECASE) for entry in ADVICE}


def _match_one(text: str) -> str | None:
    lowered = (text or "").lower()
    urdu = normalize_urdu(text or "")
    for entry in ADVICE:
        if _LATIN_RE[entry["key"]].search(lowered) or any(word in urdu for word in entry["urdu"]):
            return entry["key"]
    return None


def match_advice(text: str, context_texts: list[str] | None = None) -> str | None:
    """Key of the advice entry for this message, or None. When the message
    itself names no situation ("which one should I start with?"), the earlier
    user messages in context_texts (most recent first) are tried."""
    found = _match_one(text)
    if found:
        return found
    for earlier in context_texts or []:
        found = _match_one(earlier)
        if found:
            return found
    return None


def advice_options(key: str, language: str) -> list[str]:
    return _BY_KEY[key][LANGUAGE_FIELD.get(language, "english")]
