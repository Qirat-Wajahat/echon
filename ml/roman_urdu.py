"""Roman Urdu vocabulary for language identification and classifier input.

Roman Urdu (Urdu written in English letters) is a supported ECHON input
language. Roman Urdu has no standard spelling, so each word lists common
variants. The lexicon covers high-frequency function words, everyday
nouns/verbs, and emotion vocabulary.

`transliterate_to_urdu` is used only to prepare text for the emotion
classifier, which was trained on Urdu script. It never changes the transcript
or message shown to the user, and it never handles Devanagari: Hindi is not a
supported language.

AMBIGUOUS tokens are real words in both English and Roman Urdu ("is" = this,
"main" = I, "to" = then, "hi" = the Urdu emphatic particle, ...). They never
count as evidence for either language. The token "hi" here is an Urdu word,
not a Hindi language code.
"""

import re

_ENTRIES = {
    # pronouns
    "میں": "main mai mein me",
    "مجھے": "mujhe mujhy mjhe mujhay mujhey mujha mjhy mujy",
    "مجھ": "mujh",
    "میرا": "mera mra",
    "میری": "meri mri",
    "میرے": "mere meray",
    "ہم": "hum ham",
    "ہمیں": "humein hamein humen hamen",
    "ہمارا": "hamara humara",
    "ہماری": "hamari humari",
    "تم": "tum",
    "تمہیں": "tumhe tumhein tumhen",
    "تمہارا": "tumhara",
    "تمہاری": "tumhari",
    "آپ": "aap ap",
    "اپنا": "apna",
    "اپنی": "apni",
    "اپنے": "apne apnay",
    "وہ": "woh wo vo",
    "یہ": "yeh ye yah ya",
    "یہی": "yahi yehi yhi yahee",
    "ایسا": "aisa aesa esa",
    "ایسی": "aisi aesi esi",
    "ویسے": "waise wese",
    "اس": "is us",
    "ان": "un in",
    "انہوں": "unhon unho unhone",
    "اس نے": "usne usnay isne",
    "کوئی": "koi",
    "کچھ": "kuch kuchh kch",
    "سب": "sab",
    "کسی": "kisi",
    "کس": "kis",
    "کون": "kaun kon",
    # postpositions and particles
    "کا": "ka",
    "کی": "ki",
    "کے": "ke kay k",
    "کو": "ko",
    "سے": "se say sy",
    "نے": "ne nay",
    "پر": "par pe per",
    "تک": "tak",
    "لیے": "liye liay lye liyay",
    "ساتھ": "sath saath",
    "بعد": "baad bad",
    "پہلے": "pehle pehlay",
    "ہر": "har",
    "بھی": "bhi bi",
    "ہی": "hi",
    "تو": "to",
    "نہیں": "nahi nahin nai nhi nahee nahein",
    "نہ": "na",
    "مت": "mat",
    # auxiliaries
    "ہے": "hai hay he hy hae ha",
    "ہیں": "hain hen hn",
    "ہوں": "hoon hun hu hoo",
    "ہو": "ho",
    "تھا": "tha thaa",
    "تھی": "thi",
    "تھے": "thay the thy",
    "تھیں": "thin theen",
    "رہا": "raha rha",
    "رہی": "rahi rhi",
    "رہے": "rahe rhe rahay",
    "گیا": "gaya gya",
    "گئی": "gayi gai gyi",
    "گئے": "gaye gae",
    "ہوا": "hua howa",
    "ہوئی": "hui hoi",
    "ہوئے": "hue huay",
    "ہوگا": "hoga",
    "ہوگی": "hogi",
    # common verbs
    "کر": "kar kr",
    "کرو": "karo kro",
    "کرنا": "karna krna",
    "کرتا": "karta krta",
    "کرتی": "karti krti",
    "کرتے": "karte krte",
    "کیا": "kiya kya kia",
    "دیا": "diya dia",
    "لیا": "liya lia",
    "دے": "de",
    "لے": "le",
    "آ": "aa",
    "آیا": "aaya aya",
    "آئی": "aayi ayi",
    "آتا": "aata ata",
    "آتی": "aati ati",
    "جا": "ja",
    "جانا": "jana",
    "جاتا": "jata",
    "جاتی": "jati",
    "جائے": "jaye jaaye",
    "جائے گا": "jayega jaega",
    "جائے گی": "jayegi jaegi",
    "سکتا": "sakta skta",
    "سکتی": "sakti skti",
    "سکتے": "sakte",
    "چاہیے": "chahiye chahye chaiye chahiya chahie chahiay chahiey",
    "کہا": "kaha",
    "کہہ": "keh kehh",
    "کہتے": "kehte kahte",
    "کہتی": "kehti kahti",
    "چاہتا": "chahta",
    "چاہتی": "chahti",
    "لگ": "lag",
    "لگا": "laga",
    "لگی": "lagi",
    "لگتا": "lagta",
    "لگتی": "lagti",
    "ہوتا": "hota",
    "ہوتی": "hoti",
    "ہوتے": "hote",
    "رو": "ro",
    "رونا": "rona",
    "ہنسنا": "hansna",
    "بولا": "bola",
    "بولی": "boli",
    "دیکھ": "dekh",
    "دیکھا": "dekha",
    "سوچ": "soch",
    "سوچا": "socha",
    "سمجھ": "samajh samaj",
    "سمجھتا": "samajhta",
    "سمجھتی": "samajhti",
    "بتاؤ": "batao",
    "ملا": "mila",
    "ملی": "mili",
    "رہنا": "rehna",
    # questions, conjunctions, adverbs
    "کیوں": "kyun kyon kyu kiun",
    "کیسے": "kaise kese",
    "کیسا": "kaisa kesa",
    "کیسی": "kaisi kesi",
    "کب": "kab",
    "کہاں": "kahan kahaan",
    "کتنا": "kitna",
    "اور": "aur or",
    "لیکن": "lekin laikin lakin lekn",
    "مگر": "magar",
    "پھر": "phir fir",
    "اب": "ab",
    "ابھی": "abhi abi",
    "آج": "aaj aj",
    "کل": "kal",
    "بہت": "bohat bohot bahut bht boht bhot buhat bohut",
    "بالکل": "bilkul",
    "زیادہ": "zyada ziada zyda ziyada",
    "اتنا": "itna",
    "اتنی": "itni",
    "بس": "bas",
    "ہاں": "haan han",
    "جی": "ji jee",
    "شاید": "shayad shaid",
    "صحیح": "sahi sahee",
    "خیال": "khayal khyal",
    "مطلب": "matlab",
    "صرف": "sirf",
    "ہمیشہ": "hamesha",
    "کبھی": "kabhi",
    "اگر": "agar",
    "جب": "jab",
    "تب": "tab",
    # religious and social expressions common in everyday Urdu
    "ان شاء اللہ": "inshallah inshaallah inshaalah",
    "ان شاء": "insha",
    "اللہ": "allah",
    "ماشاء اللہ": "mashallah mashaallah",
    "الحمدللہ": "alhamdulillah alhamdolillah alhamdulilah",
    # everyday nouns
    "گھر": "ghar",
    "دل": "dil",
    "دن": "din",
    "رات": "raat rat",
    "وقت": "waqt waqat",
    "بات": "baat bat",
    "لوگ": "log",
    "دوست": "dost",
    "امی": "ammi ami",
    "ابو": "abbu abu",
    "ماں": "maa",
    "بہن": "behen behan",
    "بھائی": "bhai",
    "زندگی": "zindagi zindgi",
    "کام": "kaam kam",
    "نوکری": "naukri nokri",
    "یار": "yaar yar",
    # emotion vocabulary
    "خوش": "khush",
    "خوشی": "khushi",
    "اداس": "udaas udas",
    "اداسی": "udaasi udasi",
    "دکھ": "dukh",
    "دکھی": "dukhi",
    "غم": "gham ghum",
    "غصہ": "ghussa gussa ghusa gusa",
    "ناراض": "naraz naraaz",
    "پریشان": "pareshan preshan",
    "پریشانی": "pareshani preshani",
    "ڈر": "darr dar",
    "ڈرتا": "darta",
    "ڈرتی": "darti",
    "خوف": "khauf khof",
    "گھبراہٹ": "ghabrahat ghabrahut",
    "فکر": "fikr fikar",
    "سکون": "sukoon sukun",
    "مزہ": "maza mazaa",
    "پیار": "pyar pyaar",
    "محبت": "mohabbat muhabbat",
    "نفرت": "nafrat",
    "گھن": "ghin",
    "گندا": "ganda",
    "گندی": "gandi",
    "گندے": "gande",
    "گھٹیا": "ghatiya",
    "بدبو": "badboo badbu",
    "الٹی": "ulti",
    "بیزار": "bezaar bezar",
    "تنگ": "tang",
    "تھک": "thak",
    "تھکن": "thakan thakawat thakaan",
    "نیند": "neend nind",
    "سونا": "sona",
    "بھوک": "bhook bhuk",
    "درد": "dard",
    "بخار": "bukhar",
    "بیمار": "bimar beemar",
    "مصروف": "masroof",
    "تھکا": "thaka",
    "تھکی": "thaki",
    "اکیلا": "akela",
    "اکیلی": "akeli",
    "تنہا": "tanha",
    "آنسو": "aansu",
    "شکریہ": "shukriya shukria",
    "مبارک": "mubarak",
    "زبردست": "zabardast",
    "اچھا": "acha achha accha",
    "اچھی": "achi achhi acchi",
    "برا": "bura",
    "بری": "buri",
    "ٹھیک": "theek thik theak",
    "مشکل": "mushkil",
    "شرمندہ": "sharminda",
    "افسوس": "afsos",
    "امید": "umeed",
    "مایوس": "mayoos mayus",
    "جھوٹ": "jhoot jhut",
    "برداشت": "bardasht",
    "بدتمیزی": "badtameezi",
    "حیران": "hairan heran",
    "خطرہ": "khatra",
}

ROMAN_TO_URDU = {
    variant: urdu
    for urdu, variants in _ENTRIES.items()
    for variant in variants.split()
}
ROMAN_URDU_VARIANTS = set(ROMAN_TO_URDU)

# Real words in both languages: never evidence for either.
AMBIGUOUS = {
    "is", "us", "in", "main", "me", "to", "hi", "he", "the", "or", "par", "pe",
    "kam", "bad", "bat", "log", "din", "mat", "tab", "jab", "say", "rat", "na",
    "ab", "ho", "aa", "ja", "de", "le", "ro", "lag", "dar", "per", "bi", "ata",
    "ami", "abu", "ka", "ki", "ko", "se", "ne", "dekh", "k",
    # Informal Roman Urdu spellings that are also English words or
    # interjections: "ha" (hai / laughter), "ya" (yeh / "yeah"), "han"
    # (haan / a name), "hoo". They are transliterated only inside messages
    # already identified as Roman Urdu. ("so" = sleep is deliberately absent:
    # as an English intensifier, "so gross", it is far more common.)
    "ha", "ya", "han", "hoo",
}

ROMAN_URDU_MARKERS = ROMAN_URDU_VARIANTS - AMBIGUOUS

ENGLISH_MARKERS = {
    "i", "i'm", "im", "i've", "i'll", "i'd", "you", "you're", "your", "my", "we",
    "our", "they", "their", "it", "it's", "this", "that", "these", "those",
    "and", "but", "with", "for", "from", "about", "of", "at", "by", "on", "into",
    "was", "were", "are", "am", "be", "been", "have", "has", "had", "does",
    "did", "will", "would", "can", "can't", "could", "should", "don't",
    "didn't", "doesn't", "won't", "not", "no", "yes", "what", "why", "how",
    "when", "where", "who", "which", "if", "then", "just", "really", "very",
    "too", "also", "still", "even", "because", "feel", "feeling", "felt",
    "think", "know", "want", "need", "get", "got", "go", "going", "went",
    "come", "came", "make", "made", "today", "tomorrow", "yesterday", "now",
    "again", "always", "never", "everything", "nothing", "something",
    "everyone", "nobody", "someone", "happy", "sad", "angry", "scared",
    "excited", "nervous", "upset", "tired", "love", "hate", "like", "sorry",
    "thanks", "please", "so", "an", "a", "honestly", "literally", "believe",
    "there", "here", "him", "her", "she", "them", "said", "says", "tell",
    "told", "help", "much", "many", "more", "most", "some", "any", "all",
    "every", "well", "good", "bad", "great", "amazing", "awful", "terrible",
    "worried", "afraid", "lonely", "miss", "cry", "want", "wanna", "gonna",
    "let's", "lets",
}

LATIN_TOKEN_RE = re.compile(r"[A-Za-z']+")


def latin_tokens(text: str) -> list[str]:
    return LATIN_TOKEN_RE.findall((text or "").lower())


def count_markers(text: str) -> tuple[int, int]:
    """Return (roman_urdu_hits, english_hits) over unambiguous tokens."""
    tokens = latin_tokens(text)
    roman = sum(token in ROMAN_URDU_MARKERS for token in tokens)
    english = sum(
        token in ENGLISH_MARKERS and token not in ROMAN_URDU_VARIANTS
        for token in tokens
    )
    return roman, english


def transliterate_to_urdu(text: str, include_ambiguous: bool = True) -> str:
    """Replace known Roman Urdu words with Urdu script; keep other words as typed.

    Classifier input only. With include_ambiguous=False, words that are also
    English ("is", "the", "main") are left alone, for sentences that mix in
    English clauses.
    """
    def replace(match):
        word = match.group(0)
        lower = word.lower()
        if not include_ambiguous and lower in AMBIGUOUS:
            return word
        return ROMAN_TO_URDU.get(lower, word)
    return LATIN_TOKEN_RE.sub(replace, text or "")
