"""Emotion-, context-, and language-aware response planning for ECHON.

Grounding
  Responses follow the stages of Hill's Helping Skills model, as operationalized
  for dialogue systems by the ESConv emotional-support framework (Liu et al.,
  2021): Exploration (reflect feelings, ask open questions), Comforting
  (affirmation, reassurance), and Action (suggestions, offered only after
  exploring and with the person's permission). Emotion readings are model
  guesses, so reflections are phrased tentatively ("it sounds like"), and a
  disagreement between voice and words leads to a gentle clarifying question
  instead of a label.

This is supportive conversation scaffolding, not therapy, diagnosis, or crisis
counselling. Messages that mention self-harm get a fixed safety response that
points to real people and services.

Each reply is a plan of one or two parts (e.g. reflection + open question)
chosen by `plan_response`, rendered from phrase banks in the user's language.
Phrases said in the last few turns are skipped so replies do not repeat.
"""

import re

from ml.roman_urdu import latin_tokens
from ml.urdu_text import normalize_urdu

NEGATIVE_EMOTIONS = {"sad", "angry", "fearful", "disgust"}
POSITIVE_EMOTIONS = {"happy"}
RECENT_RESPONSE_WINDOW = 3
# Supported reply styles. "code_switched" mixes English with Urdu script;
# "code_switched_roman" mixes English with Urdu written in English letters.
# Hindi is not a supported language and has no reply style.
RESPONSE_LANGUAGES = ("english", "urdu", "roman_urdu", "code_switched", "code_switched_roman")
UNSUPPORTED_LANGUAGE_REPLY = (
    "I can understand English, Urdu (in Urdu script or written in English letters), "
    "or a mix of English and Urdu. Please rephrase your message in one of those."
)
UNCERTAIN_LANGUAGE_REPLY = (
    "I couldn't confirm that this was English or Urdu, so I haven't guessed at the words. "
    "Please try again, or choose Urdu or English as the spoken language, or type your message."
)

# Optional verified local helpline, e.g. "Pakistan: <service> <number>". Left
# empty until someone has verified a number for the deployment region.
CRISIS_RESOURCE = ""

PHRASES = {
    "english": {
        "reflect": {
            "happy": ["That sounds really lovely.", "I can hear how good this feels."],
            "sad": ["That sounds really heavy.", "It sounds like this has been weighing on you."],
            "angry": ["That sounds really frustrating.", "It makes sense that this would upset you."],
            "fearful": ["That sounds worrying.", "It sounds like a lot feels uncertain right now."],
            "disgust": ["That sounds really unpleasant.", "That doesn't sound okay at all."],
            "neutral": ["Okay, I'm with you.", "Got it."],
        },
        "ask": {
            "happy": ["What part of it are you enjoying most?", "How did it feel when it happened?"],
            "sad": ["Would you like to tell me more about what happened?", "What has been the hardest part?"],
            "angry": ["What happened?", "What bothered you most about it?"],
            "fearful": ["What is worrying you the most right now?", "What do you know about it so far?"],
            "disgust": ["What happened?", "How did you deal with it?"],
            "neutral": ["What's on your mind?", "How are you feeling about it?"],
        },
        "topic_negative": {
            "study": ["Exams and results can put a lot of pressure on you."],
            "work": ["Work worries have a way of following you home."],
            "family": ["Things with family can affect us very deeply."],
            "health": ["Health worries are really hard to sit with."],
            "relationships": ["Things with people close to us can hurt the most."],
        },
        "topic_positive": {
            "study": ["That's a real achievement."],
            "work": ["That's a real achievement."],
            "family": ["Moments like that with people you love really matter."],
            "health": ["That must be such a relief."],
            "relationships": ["Moments like that with people you love really matter."],
        },
        "clarify_masking": ["You said things are okay, but your voice sounded a little heavier than that. How are you really feeling?"],
        "clarify_words_heavier": ["What you're describing sounds hard, even though you said it calmly. How are you holding up?"],
        "clarify_uncertain": ["I want to make sure I understand you. How are you feeling about this?"],
        "lifted": ["You sound a bit lighter than a moment ago. What helped?"],
        "dropped": ["Something seems to have shifted since a moment ago. What's on your mind now?"],
        "comfort": ["It makes sense that this keeps coming back to you. It clearly matters."],
        "offer": ["Would it help to think through one small step together?",
                  "Would you like some ideas, or would you rather just talk it through for now?"],
        "advice": ["Let's work out the next steps together. A good start is to pin down what exactly needs to change, then pick one small action for today. What do you know so far?"],
        "clarify_positive_words": ['Your words sound positive, but your voice sounds a little subdued. I might be reading it wrong, but how are you feeling?'],
        "clarify_upbeat": ["What you're describing sounds disappointing, but you sound fairly upbeat. I might be reading it wrong, so how are you feeling about it?"],
        "accept_clarification": ["Thanks for telling me, I'll take your word for it."],
        "answer_question": ["That's a good question. I can't look things up right now, but I'm happy to think it through with you. What do you already know about it?"],
        "planning": ["It sounds like you are deciding between two tasks. Start with the one that has the nearer deadline, then give yourself a small, clear next step."],
        "crisis": ["I'm really glad you told me, and I'm concerned about you. You matter, and you don't have to carry this alone. "
                   "Please reach out right now to someone you trust, or to your local emergency services if you might act on these thoughts. Are you safe at the moment?"],
        "empty": ["I could not hear a message clearly. Please try again."],
    },
    "urdu": {
        "reflect": {
            "happy": ["یہ سن کر واقعی اچھا لگا۔", "لگتا ہے یہ آپ کے لیے بہت خوشی کی بات ہے۔"],
            "sad": ["یہ بہت بھاری لگ رہا ہے۔", "لگتا ہے یہ بات آپ کے دل پر بوجھ بنی ہوئی ہے۔"],
            "angry": ["یہ واقعی بہت پریشان کن لگتا ہے۔", "سمجھ میں آتا ہے کہ اس بات پر آپ کو غصہ آیا۔"],
            "fearful": ["یہ بات فکر والی لگتی ہے۔", "لگتا ہے ابھی بہت کچھ غیر یقینی ہے۔"],
            "disgust": ["یہ واقعی بہت ناگوار لگتا ہے۔", "یہ بالکل ٹھیک نہیں لگتا۔"],
            "neutral": ["ٹھیک ہے، بات سمجھ آ گئی۔", "اچھا۔"],
        },
        "ask": {
            "happy": ["آپ کو اس میں سب سے اچھا کیا لگا؟", "جب یہ ہوا تو کیسا محسوس ہوا؟"],
            "sad": ["کیا آپ مجھے کچھ اور بتانا چاہیں گے کہ کیا ہوا؟", "سب سے مشکل حصہ کیا رہا؟"],
            "angry": ["کیا ہوا تھا؟", "آپ کو سب سے زیادہ کس بات نے پریشان کیا؟"],
            "fearful": ["ابھی آپ کو سب سے زیادہ فکر کس بات کی ہے؟", "اب تک آپ کو اس بارے میں کیا معلوم ہے؟"],
            "disgust": ["کیا ہوا تھا؟", "آپ نے اس صورتحال کو کیسے سنبھالا؟"],
            "neutral": ["آپ کے ذہن میں کیا چل رہا ہے؟", "آپ اس بارے میں کیسا محسوس کر رہے ہیں؟"],
        },
        "topic_negative": {
            "study": ["امتحان اور نتائج کا دباؤ بہت زیادہ ہو سکتا ہے۔"],
            "work": ["کام کی فکریں اکثر گھر تک ساتھ آ جاتی ہیں۔"],
            "family": ["گھر والوں کی باتیں دل پر بہت گہرا اثر کرتی ہیں۔"],
            "health": ["صحت کی فکر کے ساتھ رہنا آسان نہیں ہوتا۔"],
            "relationships": ["قریبی لوگوں کی باتیں سب سے زیادہ تکلیف دیتی ہیں۔"],
        },
        "topic_positive": {
            "study": ["یہ واقعی ایک بڑی کامیابی ہے۔"],
            "work": ["یہ واقعی ایک بڑی کامیابی ہے۔"],
            "family": ["اپنوں کے ساتھ ایسے لمحے بہت قیمتی ہوتے ہیں۔"],
            "health": ["یہ تو بہت سکون کی بات ہے۔"],
            "relationships": ["اپنوں کے ساتھ ایسے لمحے بہت قیمتی ہوتے ہیں۔"],
        },
        "clarify_masking": ["آپ کے الفاظ تو ٹھیک لگ رہے ہیں، لیکن آپ کی آواز تھوڑی بوجھل لگ رہی ہے۔ اصل میں دل کا کیا حال ہے؟"],
        "clarify_words_heavier": ["آپ نے یہ بات سکون سے کہی، لیکن جو آپ بتا رہے ہیں وہ مشکل لگتا ہے۔ آپ خود کیسا محسوس کر رہے ہیں؟"],
        "clarify_uncertain": ["میں آپ کی بات ٹھیک سے سمجھنا چاہتا ہوں۔ آپ اس بارے میں کیسا محسوس کر رہے ہیں؟"],
        "lifted": ["آپ کی آواز پہلے سے کچھ ہلکی لگ رہی ہے۔ کس چیز سے فرق پڑا؟"],
        "dropped": ["لگتا ہے ابھی کچھ بدل گیا ہے۔ اس وقت آپ کے ذہن میں کیا ہے؟"],
        "comfort": ["یہ بات بار بار ذہن میں آنا سمجھ میں آتا ہے، یہ آپ کے لیے اہم ہے۔"],
        "offer": ["کیا ہم مل کر ایک چھوٹا سا اگلا قدم سوچیں؟",
                  "کیا آپ کچھ مشورے چاہیں گے، یا ابھی صرف بات کرنا چاہیں گے؟"],
        "advice": ['آئیں مل کر اگلے قدم سوچتے ہیں۔ پہلے یہ طے کریں کہ اصل میں کیا بدلنا ہے، پھر آج کے لیے ایک چھوٹا قدم چنیں۔ اب تک آپ کو کیا معلوم ہے؟'],
        "clarify_positive_words": ['آپ کے الفاظ تو مثبت لگ رہے ہیں، لیکن آپ کی آواز کچھ دھیمی سی لگ رہی ہے۔ ہو سکتا ہے میں غلط سمجھ رہا ہوں، آپ کیسا محسوس کر رہے ہیں؟'],
        "clarify_upbeat": ['جو آپ بتا رہے ہیں وہ مایوس کن لگتا ہے، لیکن آپ کی آواز کافی پُرجوش لگ رہی ہے۔ شاید میں غلط سمجھ رہا ہوں، آپ اس بارے میں کیسا محسوس کر رہے ہیں؟'],
        "accept_clarification": ['بتانے کا شکریہ، میں آپ کی بات مانتا ہوں۔'],
        "answer_question": ['اچھا سوال ہے۔ میں ابھی معلومات تلاش نہیں کر سکتا، لیکن ہم مل کر سوچ سکتے ہیں۔ آپ کو اس بارے میں پہلے سے کیا معلوم ہے؟'],
        "planning": ["لگتا ہے آپ دو کاموں میں سے انتخاب کر رہی ہیں۔ پہلے اس کام سے شروع کریں جس کی آخری تاریخ قریب ہے، پھر ایک چھوٹا اور واضح اگلا قدم طے کریں۔"],
        "crisis": ["مجھے خوشی ہے کہ آپ نے مجھے بتایا، اور مجھے آپ کی فکر ہے۔ آپ اہم ہیں، اور آپ کو یہ سب اکیلے نہیں سہنا چاہیے۔ "
                   "براہ کرم ابھی کسی قابلِ بھروسہ شخص سے بات کریں، یا اگر خطرہ محسوس ہو تو فوراً مقامی ایمرجنسی سروس سے رابطہ کریں۔ کیا آپ اس وقت محفوظ ہیں؟"],
        "empty": ["آواز صاف سنائی نہیں دی۔ براہ کرم دوبارہ کوشش کریں۔"],
    },
    "roman_urdu": {
        "reflect": {
            "happy": ["Yeh sun kar waqai acha laga.", "Lagta hai yeh aap ke liye bohat khushi ki baat hai."],
            "sad": ["Yeh bohat bhaari lag raha hai.", "Lagta hai yeh baat aap ke dil par bojh bani hui hai."],
            "angry": ["Yeh waqai bohat pareshan-kun lagta hai.", "Samajh aata hai ke is baat par aap ko ghussa aaya."],
            "fearful": ["Yeh baat fikr wali lagti hai.", "Lagta hai abhi bohat kuch ghair-yaqeeni hai."],
            "disgust": ["Yeh waqai bohat nagawar lagta hai.", "Yeh bilkul theek nahi lagta."],
            "neutral": ["Theek hai, baat samajh aa gayi.", "Acha."],
        },
        "ask": {
            "happy": ["Aap ko is mein sab se acha kya laga?", "Jab yeh hua to kaisa mehsoos hua?"],
            "sad": ["Kya aap thora aur batana chahenge ke kya hua?", "Sab se mushkil hissa kya raha?"],
            "angry": ["Kya hua tha?", "Aap ko sab se zyada kis baat ne pareshan kiya?"],
            "fearful": ["Abhi aap ko sab se zyada fikr kis baat ki hai?", "Ab tak aap ko is baare mein kya maloom hai?"],
            "disgust": ["Kya hua tha?", "Aap ne us surat-e-haal ko kaise sambhala?"],
            "neutral": ["Aap ke zehan mein kya chal raha hai?", "Aap is baare mein kaisa mehsoos kar rahe hain?"],
        },
        "topic_negative": {
            "study": ["Imtihan aur result ka pressure bohat zyada ho sakta hai."],
            "work": ["Kaam ki fikrein aksar ghar tak saath aa jati hain."],
            "family": ["Ghar walon ki baatein dil par bohat gehra asar karti hain."],
            "health": ["Sehat ki fikr ke saath rehna asaan nahi hota."],
            "relationships": ["Qareebi logon ki baatein sab se zyada takleef deti hain."],
        },
        "topic_positive": {
            "study": ["Yeh waqai ek bari kamyabi hai."],
            "work": ["Yeh waqai ek bari kamyabi hai."],
            "family": ["Apnon ke saath aise lamhe bohat qeemti hote hain."],
            "health": ["Yeh to bohat sukoon ki baat hai."],
            "relationships": ["Apnon ke saath aise lamhe bohat qeemti hote hain."],
        },
        "clarify_masking": ["Aap ke alfaaz to theek lag rahe hain, lekin aap ki aawaz thori bhaari lag rahi hai. Asal mein dil ka kya haal hai?"],
        "clarify_words_heavier": ["Aap ne yeh baat sukoon se kahi, lekin jo aap bata rahe hain woh mushkil lagta hai. Aap khud kaisa mehsoos kar rahe hain?"],
        "clarify_uncertain": ["Main aap ki baat theek se samajhna chahta hoon. Aap is baare mein kaisa mehsoos kar rahe hain?"],
        "lifted": ["Aap ki aawaz pehle se kuch halki lag rahi hai. Kis cheez se farq para?"],
        "dropped": ["Lagta hai abhi kuch badal gaya hai. Is waqt aap ke zehan mein kya hai?"],
        "comfort": ["Yeh baat baar baar zehan mein aana samajh aata hai, yeh aap ke liye ahem hai."],
        "offer": ["Kya hum mil kar ek chhota sa agla qadam sochein?",
                  "Kya aap kuch mashware chahenge, ya abhi sirf baat karna chahenge?"],
        "advice": ['Aayein mil kar agle qadam sochte hain. Pehle yeh tay karein ke asal mein kya badalna hai, phir aaj ke liye ek chhota qadam chunein. Ab tak aap ko kya maloom hai?'],
        "clarify_positive_words": ['Aap ke alfaaz to positive lag rahe hain, lekin aap ki aawaz thori dheemi si lag rahi hai. Ho sakta hai main ghalat samajh raha hoon, aap kaisa mehsoos kar rahe hain?'],
        "clarify_upbeat": ['Jo aap bata rahe hain woh mayoos-kun lagta hai, lekin aap ki aawaz kaafi khush lag rahi hai. Shayad main ghalat samajh raha hoon, aap is baare mein kaisa mehsoos kar rahe hain?'],
        "accept_clarification": ['Batane ka shukriya, main aap ki baat maanta hoon.'],
        "answer_question": ["Acha sawal hai. Main abhi maloomat talash nahi kar sakta, lekin hum mil kar soch sakte hain. Aap ko is baare mein pehle se kya maloom hai?"],
        "planning": ["Lagta hai aap do kaamon mein se faisla kar rahi hain. Pehle us kaam se shuru karein jis ki deadline qareeb hai, phir ek chhota aur wazeh agla qadam tay karein."],
        "crisis": ["Mujhe khushi hai ke aap ne mujhe bataya, aur mujhe aap ki fikr hai. Aap ahem hain, aur aap ko yeh sab akele nahi sehna chahiye. "
                   "Baraye meherbani abhi kisi bharosemand shakhs se baat karein, ya agar khatra mehsoos ho to foran local emergency service se rabta karein. Kya aap is waqt mehfooz hain?"],
        "empty": ["Aawaz saaf sunai nahi di. Baraye meherbani dobara koshish karein."],
    },
    "code_switched_roman": {
        "reflect": {
            "happy": ["Yeh sun kar really acha laga.", "Lagta hai yeh aap ke liye bohat happy moment hai."],
            "sad": ["Yeh sach mein bohat heavy lag raha hai.", "Lagta hai yeh baat aap ke dil par weigh kar rahi hai."],
            "angry": ["Yeh really frustrating lagta hai.", "Makes sense ke is baat par aap upset hain."],
            "fearful": ["Yeh baat worrying lagti hai.", "Lagta hai abhi bohat kuch uncertain hai."],
            "disgust": ["Yeh really unpleasant lagta hai.", "Yeh bilkul okay nahi lagta."],
            "neutral": ["Okay, samajh gaya.", "Got it."],
        },
        "ask": {
            "happy": ["Is mein sab se best part kya laga?", "Jab yeh hua to kaisa feel hua?"],
            "sad": ["Kya aap thora aur share karna chahenge ke kya hua?", "Sab se hard part kya raha?"],
            "angry": ["Kya hua tha?", "Sab se zyada kis baat ne bother kiya?"],
            "fearful": ["Abhi sab se zyada worry kis baat ki hai?", "Ab tak aap ko is baare mein kya pata hai?"],
            "disgust": ["Kya hua tha?", "Aap ne us situation ko kaise handle kiya?"],
            "neutral": ["Aap ke mind mein kya chal raha hai?", "Aap is baare mein kaisa feel kar rahe hain?"],
        },
        "topic_negative": {
            "study": ["Exams aur results ka pressure bohat zyada ho sakta hai."],
            "work": ["Work ki tension aksar ghar tak saath aa jati hai."],
            "family": ["Family ki baatein dil par bohat deep asar karti hain."],
            "health": ["Health ki worry ke saath rehna easy nahi hota."],
            "relationships": ["Close logon ki baatein sab se zyada hurt karti hain."],
        },
        "topic_positive": {
            "study": ["Yeh really ek bari achievement hai."],
            "work": ["Yeh really ek bari achievement hai."],
            "family": ["Apnon ke saath aise moments bohat special hote hain."],
            "health": ["Yeh to bohat relief ki baat hai."],
            "relationships": ["Apnon ke saath aise moments bohat special hote hain."],
        },
        "clarify_masking": ["Aap ke words to okay lag rahe hain, lekin aap ki voice thori heavy lag rahi hai. Honestly, aap kaisa feel kar rahe hain?"],
        "clarify_words_heavier": ["Aap ne calmly kaha, lekin jo aap describe kar rahe hain woh hard lagta hai. Aap kaise cope kar rahe hain?"],
        "clarify_uncertain": ["Main aap ko theek se samajhna chahta hoon. Aap is baare mein kaisa feel kar rahe hain?"],
        "lifted": ["Aap ki voice pehle se thori lighter lag rahi hai. Kis cheez se farq para?"],
        "dropped": ["Lagta hai abhi kuch shift hua hai. Is waqt aap ke mind mein kya hai?"],
        "comfort": ["Yeh baat baar baar mind mein aana makes sense, yeh aap ke liye important hai."],
        "offer": ["Kya hum saath mein ek small next step sochein?",
                  "Kya aap kuch ideas chahenge, ya abhi sirf baat karna chahenge?"],
        "advice": ["Let's figure out next steps together. Pehle decide karein ke exactly kya change karna hai, phir aaj ke liye ek small step choose karein. Ab tak aap ko kya pata hai?"],
        "clarify_positive_words": ['Aap ke words to positive lag rahe hain, lekin aap ki voice thori low lag rahi hai. I might be wrong, lekin aap kaisa feel kar rahe hain?'],
        "clarify_upbeat": ['Jo aap bata rahe hain woh disappointing lagta hai, lekin aap ki voice kaafi upbeat lag rahi hai. Shayad main galat hoon, aap is baare mein kaisa feel kar rahe hain?'],
        "accept_clarification": ['Thanks for telling me, main aap ki baat maanta hoon.'],
        "answer_question": ["Good question. Main abhi cheezein look up nahi kar sakta, lekin hum saath mein soch sakte hain. Aap ko is baare mein pehle se kya pata hai?"],
        "planning": ["It sounds like you are choosing between two tasks. Pehle jis ki deadline qareeb ho us se start karein, phir ek small, clear next step decide kar lein."],
        "crisis": ["Thank you for telling me, mujhe aap ki fikr hai. Aap important hain, aur aap ko yeh sab akele carry nahi karna chahiye. "
                   "Please abhi kisi trusted insaan se baat karein, ya agar danger feel ho to foran local emergency services ko contact karein. Kya aap is waqt safe hain?"],
        "empty": ["Aawaz clear nahi aayi. Please dobara try karein."],
    },
    "code_switched": {
        "reflect": {
            "happy": ["یہ سن کر really اچھا لگا۔", "لگتا ہے یہ آپ کے لیے happy moment ہے۔"],
            "sad": ["یہ واقعی بہت heavy لگ رہا ہے۔", "لگتا ہے یہ بات دل پر اثر کر رہی ہے۔"],
            "angry": ["یہ واقعی frustrating لگتا ہے۔", "اس بات پر آپ کا upset ہونا سمجھ آتا ہے۔"],
            "fearful": ["یہ بات worrying لگتی ہے۔", "لگتا ہے ابھی بہت کچھ uncertain ہے۔"],
            "disgust": ["یہ really unpleasant لگتا ہے۔", "یہ بالکل okay نہیں لگتا۔"],
            "neutral": ["اچھا، got it۔", "سمجھ گیا، okay۔"],
        },
        "ask": {
            "happy": ["اس میں آپ کو best part کیا لگا؟", "جب یہ ہوا تو آپ کو کیسا feel ہوا؟"],
            "sad": ["کیا آپ بتانا چاہیں گے کہ کیا ہوا؟", "سب سے hard part کیا تھا؟"],
            "angry": ["کیا ہوا تھا؟", "سب سے زیادہ کس بات نے bother کیا؟"],
            "fearful": ["ابھی سب سے زیادہ worry کس بات کی ہے؟", "اب تک آپ کو کیا پتا ہے؟"],
            "disgust": ["کیا ہوا تھا؟", "آپ نے اس situation کو کیسے handle کیا؟"],
            "neutral": ["آپ کے ذہن میں کیا چل رہا ہے؟", "آپ اس بارے میں کیسا feel کر رہے ہیں؟"],
        },
        "topic_negative": {
            "study": ["Exams اور results کا pressure بہت زیادہ ہو سکتا ہے۔"],
            "work": ["Work کی tension اکثر گھر تک ساتھ آ جاتی ہے۔"],
            "family": ["Family کی باتیں دل پر گہرا اثر کرتی ہیں۔"],
            "health": ["Health کی فکر کے ساتھ رہنا آسان نہیں ہوتا۔"],
            "relationships": ["قریبی لوگوں کی باتیں واقعی hurt کرتی ہیں۔"],
        },
        "topic_positive": {
            "study": ["یہ واقعی ایک بڑی achievement ہے۔"],
            "work": ["یہ واقعی ایک بڑی achievement ہے۔"],
            "family": ["اپنوں کے ساتھ ایسے moments بہت special ہوتے ہیں۔"],
            "health": ["یہ واقعی relief کی بات ہے۔"],
            "relationships": ["اپنوں کے ساتھ ایسے moments بہت خاص ہوتے ہیں۔"],
        },
        "clarify_masking": ["آپ کے الفاظ okay لگ رہے ہیں، لیکن آواز کچھ heavy لگ رہی ہے۔ کیا میں غلط سمجھ رہا ہوں؟"],
        "clarify_words_heavier": ["آپ نے سکون سے کہا، لیکن بات hard لگتی ہے۔ آپ اس سے کیسے cope کر رہے ہیں؟"],
        "clarify_uncertain": ["میں آپ کی بات سمجھنا چاہتا ہوں۔ آپ اس بارے میں کیسا feel کر رہے ہیں؟"],
        "lifted": ["آپ کی آواز پہلے سے lighter لگ رہی ہے۔ کس چیز سے فرق پڑا؟"],
        "dropped": ["لگتا ہے کچھ shift ہوا ہے۔ اس وقت ذہن میں کیا ہے؟"],
        "comfort": ["اس بات کا بار بار ذہن میں آنا makes sense، یہ آپ کے لیے اہم ہے۔"],
        "offer": ["کیا ہم مل کر ایک small next step سوچیں؟",
                  "کیا آپ کچھ ideas چاہیں گے یا ابھی صرف بات کرنا چاہیں گے؟"],
        "advice": ["Let's figure out next steps together۔ پہلے طے کریں کیا بدلنا ہے، پھر آج کے لیے ایک چھوٹا قدم چنیں۔"],
        "clarify_positive_words": ["آپ کے الفاظ positive ہیں، مگر آواز کچھ دھیمی لگ رہی ہے۔ I might be wrong—آپ کیسا محسوس کر رہے ہیں؟"],
        "clarify_upbeat": ["بات disappointing لگتی ہے، مگر آواز upbeat ہے۔ شاید میں غلط سمجھ رہا ہوں—آپ کیسا محسوس کر رہے ہیں؟"],
        "accept_clarification": ["Thanks for telling me، میں آپ کی بات مانتا ہوں۔"],
        "answer_question": ["Good question۔ میں ابھی معلومات تلاش نہیں کر سکتا، مگر ہم ساتھ سوچ سکتے ہیں۔"],
        "planning": ["It sounds like آپ دو کاموں میں انتخاب کر رہے ہیں۔ قریب deadline والے کام سے شروع کریں۔"],
        "crisis": ["Thank you for telling me، مجھے آپ کی فکر ہے۔ آپ اہم ہیں۔ Please ابھی کسی قابلِ بھروسہ شخص سے بات کریں۔ کیا آپ محفوظ ہیں؟"],
        "empty": ["آواز صاف نہیں آئی۔ Please دوبارہ کوشش کریں۔"],
    },
}

TOPIC_WORDS = {
    "health": {"sick", "ill", "hospital", "doctor", "surgery", "operation", "health", "tabiyat",
               "bimar", "beemar", "طبیعت", "بیمار", "ہسپتال", "ڈاکٹر", "آپریشن", "صحت"},
    "family": {"ammi", "abbu", "mother", "mom", "mama", "father", "dad", "papa", "family",
               "parents", "sister", "brother", "behen", "behan", "bhai", "nani", "dadi", "nana",
               "dada", "امی", "ابو", "ماں", "باپ", "بہن", "بھائی", "نانی", "دادی", "والدین"},
    "relationships": {"friend", "friends", "dost", "breakup", "boyfriend", "girlfriend",
                      "husband", "wife", "shaadi", "rishta", "partner", "دوست", "شادی",
                      "رشتہ", "شوہر", "بیوی"},
    "study": {"exam", "exams", "test", "result", "results", "paper", "class", "university",
              "uni", "school", "college", "assignment", "semester", "grades", "imtihan",
              "imtehan", "parhai", "padhai", "scholarship", "امتحان", "نتیجہ", "پڑھائی",
              "کلاس", "یونیورسٹی", "اسکول", "پرچہ"},
    "work": {"job", "office", "boss", "work", "interview", "promotion", "salary", "naukri",
             "nokri", "daftar", "نوکری", "دفتر", "تنخواہ", "انٹرویو"},
}

CRISIS_PATTERNS = [
    r"\bsuicid\w*", r"\bkill(ing)? myself\b", r"\bend(ing)? my life\b", r"\bwant to die\b",
    r"\bdon'?t want to (live|be alive)\b", r"\bself[- ]?harm\b", r"\bhurt(ing)? myself\b",
    r"\bno reason to live\b", r"\bkhud ?kushi\b", r"\bmar(na)? (jana )?chah(ta|ti)\b",
    r"\bjeena nahi chah(ta|ti)\b", r"\bzindagi khatam\b",
    "خودکشی", "خود کشی", "مرنا چاہتا", "مرنا چاہتی", "جینا نہیں چاہتا", "جینا نہیں چاہتی",
    "زندگی ختم کر",
]

ADVICE_PATTERNS = [
    r"\bwhat should i do\b", r"\bwhat do i do\b", r"\bshould i\b", r"\bany advice\b",
    r"\bhelp me decide\b", r"\bkya karu+n?\b", r"\bkya karoon\b", r"\bmashwar[ae]\b",
    r"\bwhat can i do\b", r"\bhow (?:do|can|should) i\b", r"\bany tips\b", r"\bhelp me\b",
    r"\bkaise karu+n?\b", r"\bkya kar sak(?:ta|ti)\b",
    "کیا کروں", "مشورہ", "مشورے", "کیسے کروں",
]
QUESTION_RE = re.compile(
    r"\?|؟|^\s*(?:what|why|how|when|where|who|which|can|could|is|are|do|does|kya|kyun|kaise|kab|kahan|kaun)\b",
    re.IGNORECASE)

PLANNING_WORDS = {"text mining", "machine learning", "ml", "laptop", "plan", "planning",
                  "سوچ رہی", "سوچ رہا", "کام کرو"}


def _matches(patterns, text):
    lowered = text.lower()
    return any(re.search(pattern, lowered) for pattern in patterns)


def detect_crisis(text: str) -> bool:
    return _matches(CRISIS_PATTERNS, normalize_urdu(text))


def detect_response_intent(text: str) -> str:
    """Return "advice", "question", "planning", or "general" (whole-word matches).

    A request for help is "advice"; any other question is "question", so a
    question that happens to mention a planning keyword ("machine learning",
    "laptop") is answered rather than given a deadline-planning reply.
    """
    if _matches(ADVICE_PATTERNS, normalize_urdu(text)):
        return "advice"
    if QUESTION_RE.search(normalize_urdu(text)):
        return "question"
    lowered = f" {normalize_urdu(text).lower()} "
    words = set(latin_tokens(text)) | set(lowered.split())
    for marker in PLANNING_WORDS:
        if (" " in marker and f" {marker} " in lowered) or marker in words:
            return "planning"
    return "general"


def detect_topic(text: str) -> str | None:
    words = set(latin_tokens(text)) | set(normalize_urdu(text).split())
    hits = {topic: len(words & vocabulary) for topic, vocabulary in TOPIC_WORDS.items()}
    topic = max(hits, key=hits.get)
    return topic if hits[topic] else None


def _uncertain(fused_emotions: dict | None) -> bool:
    """True when the two strongest emotions are close and point opposite ways."""
    if not fused_emotions:
        return False
    (first, first_score), (second, second_score) = sorted(
        fused_emotions.items(), key=lambda item: item[1], reverse=True)[:2]
    opposite = ({first, second} & POSITIVE_EMOTIONS) and ({first, second} & NEGATIVE_EMOTIONS)
    return bool(opposite) and first_score - second_score < 0.1


# Phrase used when the disagreement interpretation says to raise a difference.
CLARIFY_PHRASES = {
    "positive_text_negative_voice": "clarify_positive_words",
    "neutral_text_negative_voice": "clarify_masking",
    "negative_text_positive_voice": "clarify_upbeat",
    "negative_text_calm_voice": "clarify_words_heavier",
}
AUDIO_PROBLEMS = {"audio_unavailable", "poor_audio_quality", "low_audio_confidence"}


def plan_response(
    text: str,
    emotion: str | None,
    history: list[dict] | None = None,
    interpretation: dict | None = None,
    fused_emotions: dict | None = None,
) -> tuple[str, list[tuple]]:
    """Choose a strategy and the phrase slots that realize it.

    `interpretation` is the output of ml.disagreement.interpret_disagreement.
    Returns (strategy, parts) where each part is a key path into PHRASES.
    `history` holds earlier turns, oldest first, as {"emotion", "response",
    "strategy"}.
    """
    if not text.strip():
        return "empty", [("empty",)]
    if detect_crisis(text):
        return "crisis", [("crisis",)]

    interpretation = interpretation or {}
    # When the voice reading is unreliable it must not steer the reply either,
    # even silently through the fused emotion: follow the words instead.
    if interpretation.get("text_emotion") and AUDIO_PROBLEMS & set(interpretation.get("reliability_reasons", [])):
        emotion = interpretation["text_emotion"]
    emotion = emotion if emotion in PHRASES["english"]["reflect"] else None

    intent = detect_response_intent(text)
    if intent == "planning" and emotion not in NEGATIVE_EMOTIONS:
        return "planning", [("planning",)]
    if intent == "advice":
        # A request for help takes priority over any emotional observation.
        opening = [("reflect", emotion)] if emotion in NEGATIVE_EMOTIONS else []
        return "advice", opening + [("advice",)]
    if intent == "question" and emotion not in NEGATIVE_EMOTIONS and not interpretation.get("should_mention"):
        return "answer_question", [("answer_question",)]

    strategy = interpretation.get("response_strategy")
    if interpretation.get("should_mention"):
        return strategy, [(CLARIFY_PHRASES[interpretation["disagreement_type"]],)]
    if strategy == "acknowledge_clarification":
        return strategy, [("accept_clarification",), ("ask", emotion or "neutral")]
    if strategy == "respond_cautiously" or emotion is None or _uncertain(fused_emotions):
        return "respond_cautiously", [("clarify_uncertain",)]

    topic = detect_topic(text)
    previous = [turn.get("emotion") for turn in history or [] if turn.get("emotion")]
    last = previous[-1] if previous else None
    if emotion == "happy" and last in NEGATIVE_EMOTIONS:
        return "lifted", [("lifted",)]
    if emotion in NEGATIVE_EMOTIONS and last in {"happy", "neutral"}:
        return "dropped", [("dropped",)]
    if emotion in NEGATIVE_EMOTIONS and len(previous) >= 2 and all(
            earlier in NEGATIVE_EMOTIONS for earlier in previous[-2:]):
        # Third negative turn in a row: comfort, then offer (not impose) action.
        return "comfort_offer", [("comfort",), ("offer",)]

    if topic and emotion in NEGATIVE_EMOTIONS:
        opening = ("topic_negative", topic)
    elif topic and emotion in POSITIVE_EMOTIONS:
        opening = ("topic_positive", topic)
    else:
        opening = ("reflect", emotion)
    return "reflect_explore", [opening, ("ask", emotion)]


def _phrase_options(language: str, path: tuple) -> list[str]:
    node = PHRASES[language]
    for key in path:
        node = node[key]
    return node


def generate_response_plan(
    text: str,
    emotion: str | None,
    language: str,
    history: list[dict] | None = None,
    interpretation: dict | None = None,
    fused_emotions: dict | None = None,
) -> dict:
    """Return {"response", "strategy"} in the user's language and script."""
    if language == "uncertain":
        # Speech whose language could not be confirmed as English or Urdu
        # (for example Whisper detected Hindi). Nothing is guessed or relabelled.
        return {"response": UNCERTAIN_LANGUAGE_REPLY, "strategy": "uncertain_language"}
    if language == "unsupported":
        # E.g. Devanagari (Hindi); a rejected transcript is empty, so this is
        # checked before the empty-input reply.
        return {"response": UNSUPPORTED_LANGUAGE_REPLY, "strategy": "unsupported_language"}
    if not text.strip():
        language = language if language in PHRASES else "english"
    elif language not in RESPONSE_LANGUAGES:
        return {"response": UNSUPPORTED_LANGUAGE_REPLY, "strategy": "unsupported_language"}
    strategy, parts = plan_response(text, emotion, history, interpretation, fused_emotions)

    recent = [turn.get("response") or "" for turn in (history or [])[-RECENT_RESPONSE_WINDOW:]]
    exhausted = all(
        all(any(option in said for said in recent) for option in _phrase_options(language, path))
        for path in parts
    )
    if exhausted and strategy not in {"crisis", "empty", "planning", "reflect_explore", "advice",
                                      "answer_question"}:
        # Asking the same clarifying or comforting line twice in a row reads as
        # scripted; fall back to reflecting and exploring.
        fallback = emotion if emotion in PHRASES["english"]["reflect"] else "neutral"
        strategy, parts = "reflect_explore", [("reflect", fallback), ("ask", fallback)]

    rendered = []
    for path in parts:
        options = _phrase_options(language, path)
        fresh = [option for option in options if not any(option in said for said in recent)]
        if not fresh and path[0].startswith("topic_"):
            # A topic line said recently: reflect the feeling instead.
            reflect = emotion if emotion in PHRASES["english"]["reflect"] else "neutral"
            options = _phrase_options(language, ("reflect", reflect))
            fresh = [option for option in options if not any(option in said for said in recent)]
        rendered.append((fresh or options)[0])
    response = " ".join(rendered)
    if strategy == "crisis" and CRISIS_RESOURCE:
        response = f"{response} {CRISIS_RESOURCE}"
    return {"response": response, "strategy": strategy}


def generate_response(text: str, emotion: str | None, language: str, **context) -> str:
    """Convenience wrapper returning only the response text."""
    return generate_response_plan(text, emotion, language, **context)["response"]
