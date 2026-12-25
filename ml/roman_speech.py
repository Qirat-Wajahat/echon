"""How ECHON says Roman Urdu ("mujhe bata do kya hua") out loud.

Roman Urdu read with English rules is unintelligible, so each word takes the
first route that fits:
  1. a known Urdu word -> its Urdu spelling, pronounced by eSpeak's Urdu rules
  2. an English word   -> English pronunciation
  3. any other word    -> letter-to-sound rules for Roman Urdu spelling

Used for speech only. It never changes how a message is understood, so words
can be added here without touching the emotion model's input (ml/roman_urdu.py).
"""

import re

from ml.roman_urdu import AMBIGUOUS, ROMAN_TO_URDU

# Words ECHON says that the understanding dictionary does not list.
_SPOKEN = """
sun سن|waqai واقعی|waqayi واقعی|bhaari بھاری|bojh بوجھ|bani بنی|guzar گزر|takleef تکلیف|deh دہ|kun کن|sabr صبر
jawab جواب|wali والی|wala والا|walon والوں|ghair غیر|yaqeeni یقینی|baare بارے|hona ہونا|hone ہونے|fitri فطری
intezar انتظار|nagawar ناگوار|mehsoos محسوس|mehsus محسوس|khaas خاص|baanti بانٹی|thora تھوڑا|thori تھوڑی|thode تھوڑے
batana بتانا|batane بتانے|batayein بتائیں|batayen بتائیں|bataya بتایا|bata بتا|bataen بتائیں|chahenge چاہیں گے|chahte چاہتے
chahti چاہتی|chahta چاہتا|chahein چاہیں|chahe چاہے|hissa حصہ|khud خود|sambhal سنبھال|sambhala سنبھالا|sambhalna سنبھالنا
cheez چیز|cheezein چیزیں|cheezon چیزوں|si سی|sa سا|se سے|madad مدد|milegi ملے گی|mil مل|milti ملتی|milni ملنی|mila ملا|mili ملی
bajaye بجائے|ise اسے|use اسے|usi اسی|inhein انہیں|unhein انہیں|unhe انہیں|maloom معلوم|maloomat معلومات|surat صورت|haal حال
zehan ذہن|chal چل|chalo چلو|chalein چلیں|chalen چلیں|chalna چلنا|imtihan امتحان|fikrein فکریں|aksar اکثر|baatein باتیں|baaton باتوں
gehra گہرا|asar اثر|sehat صحت|asaan آسان|aasan آسان|aasaan آسان|qareebi قریبی|qareeb قریب|logon لوگوں|deti دیتی|deta دیتا|dete دیتے
ek ایک|aik ایک|bari بڑی|bara بڑا|bare بڑے|barey بڑے|kamyabi کامیابی|apnon اپنوں|aise ایسے|aisa ایسا|aisi ایسی|lamhe لمحے
qeemti قیمتی|alfaaz الفاظ|aawaz آواز|awaz آواز|asal اصل|kahi کہی|kaha کہا|kahein کہیں|jo جو|samajhna سمجھنا|samajhne سمجھنے|samajh سمجھ
samjha سمجھا|samjhi سمجھی|samjhane سمجھانے|halki ہلکی|halka ہلکا|farq فرق|para پڑا|badal بدل|badla بدلا|badalna بدلنا|baar بار|aana آنا
aaye آئے|aayi آئی|aaya آیا|aayein آئیں|aayegi آئے گی|ahem اہم|utha اٹھا|saaf صاف|aahista آہستہ|chhota چھوٹا|chota چھوٹا|choti چھوٹی|agla اگلا
agle اگلے|qadam قدم|sochein سوچیں|sochte سوچتے|sochta سوچتا|socho سوچو|mashware مشورے|mashwara مشورہ|aam عام|tor طور|tay طے|karein کریں
karna کرنا|karne کرنے|karenge کریں گے|karunga کروں گا|karungi کروں گی|chunein چنیں|chun چن|dheemi دھیمی|ghalat غلط|galat غلط|ghalti غلطی|kaafi کافی
kafi کافی|maanti مانتی|sawal سوال|talash تلاش|do دو|kaamon کاموں|faisla فیصلہ|shuru شروع|jis جس|jise جسے|jisse جس سے|wazeh واضح|akele اکیلے|akela اکیلا
sehna سہنا|baraye برائے|meherbani مہربانی|bharosemand بھروسہ مند|bharosa بھروسہ|shakhs شخص|foran فوراً|rabta رابطہ|mehfooz محفوظ|sanjeedgi سنجیدگی
itne اتنے|itna اتنا|itni اتنی|shadeed شدید|ehsasaat احساسات|jate جاتے|jati جاتی|jata جاتا|lage لگے|laga لگا|lagega لگے گا|lagana لگانا|sachi سچی|sach سچ
sakein سکیں|rahein رہیں|rahega رہے گا|raho رہو|paas پاس|jayein جائیں|jayenge جائیں گے|jaye جائے|wohi وہی|nuqsan نقصان|door دور|dein دیں|den دیں|dena دینا
dene دینے|doon دوں|di دی|insaan انسان|mojood موجود|parh پڑھ|parha پڑھا|parhai پڑھائی|pohanchne پہنچنے|pohanch پہنچ|der دیر|baith بیٹھ|jaari جاری
rakh رکھ|rakhein رکھیں|rakhne رکھنے|rakhta رکھتا|rakho رکھو|maayne معنے|sake سکے|seedha سیدھا|poochein پوچھیں|poochne پوچھنے|poocha پوچھا|pucho پوچھو
khudkushi خودکشی|paida پیدا|raaz راز|waada وعدہ|wada وعدہ|behtar بہتر|aaram آرام|yahin یہیں|yahan یہاں|wahan وہاں|dekhte دیکھتے|dekhne دیکھنے|dekho دیکھو
dekhenge دیکھیں گے|dikhayein دکھائیں|jism جسم|zaroori ضروری|zaroor ضرور|zaroorat ضرورت|khana کھانا|khane کھانے|khayein کھائیں|khao کھاؤ|jaldi جلدی|tabiyat طبیعت
tabiyat طبیعت|wa و|alaikum علیکم|assalam السلام|sunne سننے|sunti سنتی|sunayein سنائیں|sunao سناؤ|suniye سنیے|suna سنا|sunai سنائی|tayyar تیار|koshish کوشش|dono دونوں
mutabiq مطابق|huroof حروف|likhi لکھی|likh لکھ|likho لکھو|jula جلا|andaaz انداز|andaza اندازہ|dobara دوبارہ|lein لیں|lene لینے|lete لیتے|lena لینا|mumkin ممکن
pakka پکا|wazahat وضاحت|judi جڑی|bana بنا|banti بنتی|banta بنتا|baaqi باقی|ilawa علاوہ|waisa ویسا|khatam ختم|dua دعا|hon ہوں|khamoshi خاموشی|farz فرض|oh اوہ
boriyat بوریت|gaane گانے|filmein فلمیں|pasand پسند|khabar خبر|khush خوش|khushi خوشی|poori پوری|poora پورا|poore پورے|shaam شام|mazay مزے|maze مزے|maza مزہ|mazedaar مزیدار
aadhi آدھی|pareshaniyan پریشانیاں|pareshan پریشان|pareshani پریشانی|chai چائے|khoob خوب|kitab کتاب|saathi ساتھی|saath ساتھ|jeete جیتے|achay اچھے|ache اچھے|alag الگ
mausam موسم|bahar باہر|nikalna نکلنا|nikal نکل|dimagh دماغ|dimag دماغ|ghuma گھما|khel کھیل|lateefa لطیفہ|ustad استاد|barf برف|shagird شاگرد|zameen زمین|roz روز
biryani بریانی|masla مسئلہ|maslay مسئلے|din دن|dino دنوں|pi پی|so سو|jao جاؤ|aao آؤ|karachi کراچی|lahore لاہور|pakistan پاکستان|eid عید
mareez مریض|aakhirkar آخرکار|sar سر|paani پانی|pani پانی|piyen پئیں|piyo پیو|peena پینا|tez تیز|teen تین|zukaam زکام|garam گرم|saans سانس|pait پیٹ|maaf معاف|kijiye کیجیے
himmat ہمت|dil دل|dard درد|raat رات|subah صبح|neend نیند|dost دوست|yaar یار|arey ارے|are ارے|wah واہ|bilkul بالکل|shayad شاید|zindagi زندگی|mushkil مشکل|thak تھک|thakan تھکن
jahan جہاں|kitne کتنے|kitni کتنی|kyunke کیونکہ|toh تو|sabse سب سے|wajah وجہ|taraf طرف|samne سامنے|upar اوپر|neeche نیچے|andar اندر|tumhare تمہارے|unka ان کا|uska اس کا|uski اس کی|honge ہوں گے|lo لو|dedo دے دو|bolo بولو|baje بجے|wapas واپس|aate آتے|gum غم|hansi ہنسی|hans ہنس|mazaaq مذاق|mazaq مذاق|kahani کہانی|sunoge سنو گے|bataiye بتائیے|dheere دھیرے|zara ذرا|bhookh بھوک|chutti چھٹی|dhoop دھوپ|baarish بارش|barish بارش
gussa غصہ|ghussa غصہ|dar ڈر|udaas اداس|akelapan اکیلا پن|jaan جان|baat بات|theek ٹھیک|thik ٹھیک|matlab مطلب|lagta لگتا|lagti لگتی|raha رہا|rahi رہی|rahe رہے|abhi ابھی|phir پھر
"""
SPOKEN = {}
for _entry in re.split(r"[|\n]", _SPOKEN):
    if _entry.strip():
        _word, _urdu = _entry.strip().split(" ", 1)
        SPOKEN[_word] = _urdu

# English words people use inside Roman Urdu whose spelling could pass for Urdu.
_ENGLISH = set("""a an the i is it are am do does sun door use teen bare ache sake maze den tor of on off or to us me my mine we you your he she his her its if in into so no not at as by be
been best better big bore boring both box boss break busy but call calm can car chat check chill class clear close coffee cold college computer
contact cool could cricket crush cute data date day days deadline deal decide deep did different difficult dinner doctor done down draft dream drama dude
each early easy eat echon email emergency end energy english enjoy enough even evening ever every exam exams exactly exercise explain
fact fail fair family fan far fast favourite favorite feel feeling feelings few final fine first fix focus food for free fresh friend friends from full fun funny future
game get gift give go goal god good got grade great group gym had half happen happy hard has have head heart hello help here hey hi home honest honestly hope hostel hot hour house how human hurt
idea ideas important interview job joke judge just keep kind know lab laptop last late laugh leave left less let life light like line list listen little live local long look lost lot love low luck lunch
mad make man manage many match matter maybe mean medical meeting meme mental message mind miss mistake mobile moment money mood more morning move movie much music must
name near need never new news next nice night none nope normal note nothing now number office ok okay old once one only open option other our out over own
pain paper parents part party pass patient perfect person phone photo pizza place plan play please point possible post power practice presentation pressure problem process program project promise proud
question quick quiet quiz rain ready real really reason relax relief report rest result results right room routine sad safe same say school score screen season secret see self semester send sense serious series service share short should show sick simple sir sister skip sleep slow small smile
social some song soon sorry sort sound special stage start stay step still stop story strange stress strong student study stuff success suicide support sure sweet
take talk task tea teacher team tell tension test text than thank thanks that them then there these they thing things think this those thought through time tired today together tomorrow tonight too top topic totally touch tough traffic trip true trust try turn type
uni university up urdu use very video vibe viva voice wait wake walk want was watch water way weather week weekend weight welcome well were what when where which while who why will win wish with won word words work world worry worst would wow write wrong yes yet yesterday young""".split())
_ENGLISH_SHAPE = re.compile(r"tion|ing$|ght|ough|ck|^wh|x|ous$|ful$|ment$|ness$|[^aeiou]ly$|ies$|[bcdfgklmnprstvz]ed$|qu|[^aeiou]le$|sh(ion|ed)$")
_URDU_SHAPE = re.compile(r"aa|kh|gh|bh|dh|jh|chh|q(?!u)|(ein|oon|iyan|iyon|iye|unga|ungi|enge|ega|egi|oge|ogi|ayi|aya|aye)$")
_NOT_URDU = {"soon", "moon", "noon", "afternoon", "cartoon", "balloon", "spoon", "protein", "goodbye", "birthday"}

# Longest spellings first. Output uses only symbols the voice model knows.
_SOUNDS = [
    ("chh", "ʧʰ"), ("kh", "kʰ"), ("gh", "ɣ"), ("bh", "bʰ"), ("ph", "pʰ"), ("th", "tʰ"), ("dh", "dʰ"), ("jh", "ʤʰ"),
    ("ch", "ʧ"), ("sh", "ʃ"), ("aa", "aː"), ("ee", "iː"), ("oo", "uː"), ("ii", "iː"), ("ai", "ɛː"), ("ay", "eː"),
    ("ei", "eː"), ("ey", "eː"), ("au", "ɔː"), ("ie", "iː"), ("b", "b"), ("c", "k"), ("d", "d"), ("f", "f"), ("g", "ɡ"),
    ("h", "h"), ("j", "ʤ"), ("k", "k"), ("l", "l"), ("m", "m"), ("n", "n"), ("p", "p"), ("q", "q"), ("r", "ɾ"),
    ("s", "s"), ("t", "t"), ("v", "ʋ"), ("w", "ʋ"), ("x", "ks"), ("y", "j"), ("z", "z"), ("e", "eː"), ("o", "oː"),
    ("a", "ə"), ("i", "ɪ"), ("u", "ʊ"),
]
_FINAL = [("oon", "ũː"), ("ein", "ẽː"), ("ain", "ɛ̃ː"), ("a", "aː"), ("i", "iː"), ("u", "uː")]
_VOWEL = "aiuəɪʊeoɛɔãẽũ"


def sound_out(word: str) -> str:
    """Approximate pronunciation of a Roman Urdu word from its spelling."""
    word, ending = re.sub(r"[^a-z]", "", word.lower()), ""
    for letters, sound in _FINAL:
        if word.endswith(letters) and len(word) > len(letters):
            word, ending = word[: -len(letters)], sound
            if letters in "aiu" and word[-1] in "aeiou":  # "...ai", "...au" are one vowel
                word, ending = word + letters, ""
            break
    out, i = "", 0
    while i < len(word):
        letters, sound = next(((a, b) for a, b in _SOUNDS if word.startswith(a, i)), (word[i], ""))
        out += sound
        i += len(letters)
    out += ending
    # Stress falls on the first long vowel, else on the first vowel.
    long = re.search(rf"[{_VOWEL}]\u0303?ː", out) or re.search(rf"[{_VOWEL}]", out)
    return out[: long.start()] + "ˈ" + out[long.start():] if long else out


def _known(word: str) -> str | None:
    return SPOKEN.get(word) or ROMAN_TO_URDU.get(word)


def _either(word: str, mixed: bool) -> bool:
    """Spelled the same in both languages ("so", "main", "are") in mixed text."""
    lower = word.lower()
    return mixed and _known(lower) is not None and (lower in AMBIGUOUS or lower in _ENGLISH)


def word_route(word: str, mixed: bool) -> tuple[str, str]:
    """("ur", Urdu spelling) | ("en", word) | ("ipa", sounds) for one word.

    `mixed`: the sentence also contains English, so a word that is spelled the
    same in both languages is read as English unless routes() finds an Urdu
    neighbour."""
    lower = word.lower().strip("'")
    if "'" in lower or (mixed and (lower in AMBIGUOUS or lower in _ENGLISH)):
        return "en", word
    known = _known(lower)
    if known:
        return "ur", known
    if lower in _ENGLISH or lower in _NOT_URDU or _ENGLISH_SHAPE.search(lower) or len(lower) < 2:
        return "en", word
    if mixed and not _URDU_SHAPE.search(lower):
        return "en", word
    return "ipa", sound_out(lower)


def routes(text: str, mixed: bool) -> list[tuple[str, str]]:
    """The whole text as (route, piece); neighbours with one route are joined."""
    tokens = re.findall(r"([A-Za-z']+)|([^A-Za-z']+)", text)
    words = [word for word, _ in tokens if word]
    chosen = [word_route(word, mixed) for word in words]
    # "ka din", "so jao": a word of both languages follows the clear word next
    # to it, first from the left and then from the right.
    clear = [None if _either(word, mixed) else route != "en" for word, (route, _) in zip(words, chosen)]
    pauses, count = set(), 0  # word positions that start after punctuation
    for word, other in tokens:
        if word:
            count += 1
        elif re.search(r"[^\s]", other):
            pauses.add(count)
    for order, step in ((range(len(words)), 0), (reversed(range(len(words))), 1)):
        previous = None
        for i in order:
            if i + step in pauses:
                previous = None
            if clear[i] is None and previous is not None:
                clear[i] = previous
            previous = clear[i]
    out, position = [], 0
    for word, other in tokens:
        if word:
            route, piece = chosen[position]
            if _either(word, mixed) and clear[position]:
                route, piece = "ur", _known(word.lower())
            position += 1
        else:
            route, piece = (out[-1][0] if out else "en"), other
        if out and out[-1][0] == route:
            out[-1] = (route, out[-1][1] + piece)
        else:
            out.append((route, piece))
    return [(route, piece.strip()) for route, piece in out if piece.strip()]
