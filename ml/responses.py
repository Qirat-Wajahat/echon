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

from ml.feelings import names_own_sadness
from ml.advice_library import ADVICE, ADVICE_PATTERNS as SHARED_ADVICE_PATTERNS, advice_options, is_technical, match_advice
from ml.dialogue import physical_states
from ml.dialogue_state import thread_is_negative
from ml.conversation_intent import has_good_event
from ml.small_talk import (SMALL_TALK_PHRASES, awaited_item, detect_activity, detect_symptom,
                           is_laughing, previous_user_activity, waiting_for)
from ml.dialogue_state import FOLLOWUP_TOKENS, track_state
from ml.feeling_lines import FEELING_LINES, FEELING_QUESTIONS
from ml.roman_urdu import latin_tokens
from ml.urdu_text import normalize_urdu

NEGATIVE_EMOTIONS = {"sad", "angry", "fearful", "disgust"}
POSITIVE_EMOTIONS = {"happy"}
RECENT_RESPONSE_WINDOW = 3
# A phrase counts as already said when its opening appears in an earlier
# reply. The backend cuts stored replies to 500 characters, so a long phrase
# at the end of a long reply would otherwise never be recognised.
SAID_KEY_CHARS = 60


SENTENCE_END = re.compile(r"(?<=[.!?۔؟])\s+")


def _said_at(option: str, responses: list[str]) -> int:
    """Index of the latest reply that contains this phrase, or any one of its
    sentences, or -1. Sentence by sentence because a filled-in phrase ("I
    can't look up X ... If you tell me ...") repeats its fixed sentences even
    when the topic differs."""
    keys = [part.strip()[:SAID_KEY_CHARS] for part in SENTENCE_END.split(option) if part.strip()]
    for index in range(len(responses) - 1, -1, -1):
        if any(key in responses[index] for key in keys):
            return index
    return -1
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

# Added to every crisis reply. 1122 is Pakistan's official emergency service.
# Helpline numbers printed for Pakistan disagree between sources (checked
# 2026-12-25), so the app links to a maintained directory, findahelpline.com,
# instead of quoting a private number that may have changed.
CRISIS_RESOURCE = {
    "english": "If you might act on these thoughts, call 1122 in Pakistan or your local emergency number, at any hour.",
    "urdu": "اگر لگے کہ خود کو روکنا مشکل ہو رہا ہے تو کسی بھی وقت پاکستان میں 1122 یا اپنے علاقے کے ایمرجنسی نمبر پر کال کریں۔",
    "roman_urdu": "Agar lage ke khud ko rokna mushkil ho raha hai to kisi bhi waqt Pakistan mein 1122 ya apne ilaqe ke emergency number par call karein.",
    "code_switched_roman": "Agar lage ke khud ko rokna mushkil ho raha hai to kisi bhi waqt Pakistan mein 1122 ya apne local emergency number par call karein.",
    "code_switched": "اگر لگے کہ خود کو روکنا مشکل ہو رہا ہے تو کسی بھی وقت پاکستان میں 1122 یا اپنے local emergency number پر call کریں۔",
}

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
            "neutral": ["Tell me a bit more?", "How are you feeling about it?"],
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
        "lifted": ["You seem a bit lighter than a moment ago. What helped?"],
        "comfort": ["It makes sense that this keeps coming back to you. It clearly matters."],
        "offer": ["Would it help to think through one small step together?",
                  "Would you like some ideas, or would you rather just talk it through for now?"],
        "advice": ["Let's work out the next steps together. A good start is to pin down what exactly needs to change, then pick one small action for today. What do you know so far?"],
        "clarify_positive_words": ['Your words sound positive, but your voice sounds a little subdued. I might be reading it wrong, but how are you feeling?'],
        "clarify_upbeat": ["What you're describing sounds disappointing, but you sound fairly upbeat. I might be reading it wrong, so how are you feeling about it?"],
        "accept_clarification": ["Thanks for telling me, I'll take your word for it."],
        "answer_question": ["That's a good question. I can't look things up right now, but I'm happy to think it through with you. What do you already know about it?"],
        "planning": ["It sounds like you are deciding between two tasks. Start with the one that has the nearer deadline, then give yourself a small, clear next step."],
        "crisis": ["I'm really glad you told me, and I'm so sorry it hurts this much. You matter. Pain this strong can ease, even when it feels like it never will, and you don't have to get through it alone. Are you safe right now?",
                   "Thank you for trusting me with this. I'm taking it seriously, and I'm not going to rush you or judge you. You deserve someone beside you through this. Do you feel safe at this moment?"],
        "crisis_comfort": ["I'm so sorry it has got this heavy. Nobody gets to this point overnight, so you've probably been holding on for a long time, maybe without anyone noticing. You don't have to be strong here. When you say that, is it that everything is too much right now, or have you been having thoughts of ending your life? You can tell me either way.",
                   "I'm glad you said that out loud instead of carrying it quietly. Feeling this way doesn't mean anything is wrong with you. I'm asking plainly because the answer matters: are you worn out by it all, or have you been thinking about ending your life?"],
        "crisis_listen": ["Thank you for telling me. I'm relieved it isn't that, and being this worn out is still a lot to live with. What has been taking the most out of you lately?",
                   "Okay. Then let's just stay with how tired you are. You don't have to fix anything right now. What has today been like?"],
        "crisis_stay": ["I'm still here, and I'm listening. You don't have to explain it well. What feels heaviest at the moment?",
                   "That much weight for this long would wear anyone down. Take your time. Is there one part of it you'd like to put down here first?"],
        "crisis_unsafe": ["Thank you for being honest with me. Please don't stay alone with this: go to the nearest person you trust and tell them exactly what you told me, and move anything you could hurt yourself with out of reach. Can you do that right now?",
                          "I'm worried about you, and I'm a program, so I can't come to where you are. A person can. Please make one call now, or hand your phone to someone near you and let them read this. Who is closest to you?"],
        "crisis_other_unsafe": ["Then this needs help right now. Call 1122, or your local emergency number, and stay with them until someone arrives, as long as you are safe yourself. You don't have to handle this alone."],
        "crisis_checkin": ["I'm relieved to hear that. Who could sit with you, or be on the phone with you, for a while tonight? You can keep talking to me too, about this or anything else."],
        "crisis_other": ["That's frightening to carry, and it says a lot that you're looking out for them. Stay with them if you can, ask them directly and calmly if they are thinking about suicide (asking does not put the idea in their head), and don't promise to keep it secret. Are they safe at the moment?"],
        "agree_ack": ["Sounds like a plan.", "Good, that seems like the right call.", "Glad that feels right to you."],
        "acknowledge": ["Alright.", "Sure, take your time.", "Okay, I'm here whenever you want to continue."],
        "thanks_reply": ["You're welcome.", "Anytime."],
        "disagree_ack": ["Fair enough, I may have read that wrong. What would work better for you?",
                         "Okay, that's not it then. How do you see it?"],
        "state": {
            "tired": ["That sounds draining.", "Running on empty like that is hard."],
            "sleep": ["Sounds like your body is asking for rest.", "Sleep sounds like the right priority."],
            "hungry": ["Being hungry makes everything harder."],
            "unwell": ["I'm sorry you're not feeling well.", "That sounds uncomfortable."],
            "busy": ["That's a lot on your plate."],
        },
        "listening": ["Go ahead, I'm listening.", "I'm listening, take your time."],
        "greet": {"greeting": ["Hi!", "Hello!"], "salam": ["Wa alaikum assalam!"]},
        "greet_ask": ["How are you doing today?", "What's on your mind today?"],
        "how_are_you": ["I'm here and ready to listen, thanks for asking. How are you?"],
        "about": {
            "identity": ["I'm ECHON, a listening assistant. I'm a computer program, not a person, and I try to "
                         "understand both what you say and how you say it."],
            "abilities": ["I listen to what you say, in English, Urdu or a mix of both, and to how you say it, and I "
                          "try to respond to how you're feeling. I can't look up facts or information."],
            "languages": ["Yes. I understand English, Urdu in Urdu script, Urdu written in English letters, and a "
                          "mix of English and Urdu."],
        },
        "closing": ["Okay, take care. I'm here whenever you want to talk again.", "Sounds good. Talk to you later."],
        "explain": {
            "advice": ["I meant: instead of trying to fix everything at once, pick one small, concrete thing you "
                       "could do today. What feels manageable?"],
            "lookup": ["I meant that I can't look up facts or information right now, so I can't answer that "
                       "properly. I can still think it through with you if you like."],
            "default": ["I just meant I'd like to understand what's going on for you. Tell me in your own words, "
                        "whatever feels important."],
        },
        "advice_topic": ["Let's work out the next steps regarding {topic} together. A good start is to pin down what "
                         "exactly needs to change, then pick one small action for today. What do you know so far?"],
        "answer_topic": ["I can't look up information about {topic} right now, so I can't give you a reliable "
                         "answer. If you tell me what you already know, we can think it through together.",
                         "I can't look up {topic} either, so I'd rather not guess. What have you read or been told about it so far?"],
        "clarified": {"topic": ["Thanks for clarifying. What's been happening with {topic}?"],
                      "plain": ["Thanks for clarifying. Tell me a bit more about what you meant."]},
        "thread_ack": ["Got it, so that's connected to it too.", "I see, so that's part of it too."],
        "thread_ask": ["How is that affecting you?", "What part of it weighs on you most?"],
        "still": ["I'm sorry it's still this heavy. Has anything changed since earlier, or does it feel the same?"],
        "contrast": ["So not everything felt easy. How did that part feel?"],
        "own_plan": {"decided": ["Sounds like a good plan. Good luck with it."],
                     "tentative": ["That sounds like a good step. How do you think you'd start?"]},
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
            "neutral": ["اس کے بارے میں کچھ اور بتائیں؟", "آپ کو اس بارے میں کیسا لگ رہا ہے؟"],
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
        "clarify_uncertain": ["میں آپ کی بات ٹھیک سے سمجھنا چاہتی ہوں۔ آپ اس بارے میں کیسا محسوس کر رہے ہیں؟"],
        "lifted": ["لگتا ہے دل پہلے سے کچھ ہلکا ہے۔ کس چیز سے فرق پڑا؟"],
        "comfort": ["یہ بات بار بار ذہن میں آنا سمجھ میں آتا ہے، یہ آپ کے لیے اہم ہے۔"],
        "offer": ["کیا ہم مل کر ایک چھوٹا سا اگلا قدم سوچیں؟",
                  "کیا آپ کچھ مشورے چاہیں گے، یا ابھی صرف بات کرنا چاہیں گے؟"],
        "advice": ['آئیں مل کر اگلے قدم سوچتے ہیں۔ پہلے یہ طے کریں کہ اصل میں کیا بدلنا ہے، پھر آج کے لیے ایک چھوٹا قدم چنیں۔ اب تک آپ کو کیا معلوم ہے؟'],
        "clarify_positive_words": ['آپ کے الفاظ تو مثبت لگ رہے ہیں، لیکن آپ کی آواز کچھ دھیمی سی لگ رہی ہے۔ ہو سکتا ہے میں غلط سمجھ رہی ہوں، آپ کیسا محسوس کر رہے ہیں؟'],
        "clarify_upbeat": ['جو آپ بتا رہے ہیں وہ مایوس کن لگتا ہے، لیکن آپ کی آواز کافی پُرجوش لگ رہی ہے۔ شاید میں غلط سمجھ رہی ہوں، آپ اس بارے میں کیسا محسوس کر رہے ہیں؟'],
        "accept_clarification": ['بتانے کا شکریہ، میں آپ کی بات مانتی ہوں۔'],
        "answer_question": ['اچھا سوال ہے۔ میں ابھی معلومات تلاش نہیں کر سکتی، لیکن ہم مل کر سوچ سکتے ہیں۔ آپ کو اس بارے میں پہلے سے کیا معلوم ہے؟'],
        "planning": ["لگتا ہے دو کاموں میں سے ایک چننا ہے۔ پہلے اس کام سے شروع کریں جس کی آخری تاریخ قریب ہے، پھر ایک چھوٹا اور واضح اگلا قدم طے کریں۔"],
        "crisis": ["اچھا کیا کہ آپ نے مجھے بتایا، اور مجھے بہت افسوس ہے کہ تکلیف اتنی زیادہ ہے۔ آپ اہم ہیں۔ اتنا شدید درد بھی کم ہو سکتا ہے، چاہے ابھی ایسا نہ لگے، اور آپ کو یہ اکیلے نہیں سہنا۔ کیا آپ اس وقت محفوظ ہیں؟",
                   "مجھ پر بھروسہ کرنے کا شکریہ۔ میں اس بات کو سنجیدگی سے لے رہی ہوں، نہ کوئی جلدی ہے نہ کوئی الزام۔ اس وقت کسی کو آپ کے ساتھ ہونا چاہیے۔ کیا ابھی آپ خود کو محفوظ سمجھتے ہیں؟"],
        "crisis_comfort": ["مجھے بہت افسوس ہے کہ بات اتنی بھاری ہو گئی ہے۔ انسان ایک دن میں یہاں تک نہیں پہنچتا، لگتا ہے آپ بہت دیر سے سب کچھ اکیلے سنبھال رہے ہیں۔ یہاں آپ کو مضبوط بننے کی ضرورت نہیں۔ آپ کا مطلب یہ ہے کہ ابھی سب کچھ حد سے زیادہ ہے، یا زندگی ختم کرنے کے خیال بھی آتے ہیں؟ جو بھی ہو، آپ مجھے بتا سکتے ہیں۔",
                   "اچھا کیا کہ آپ نے یہ کہہ دیا، چپ چاپ سہتے رہنا بہت مشکل ہوتا ہے۔ ایسا محسوس کرنے کا مطلب یہ نہیں کہ آپ میں کوئی کمی ہے۔ سیدھا پوچھ رہی ہوں کیونکہ جواب اہم ہے: کیا یہ سب کی تھکن ہے، یا زندگی ختم کرنے کے خیال بھی آ رہے ہیں؟"],
        "crisis_listen": ["بتانے کا شکریہ۔ سکون ہوا کہ وہ بات نہیں، لیکن اتنی تھکن کے ساتھ جینا بھی بہت مشکل ہے۔ آج کل سب سے زیادہ کیا چیز تھکا رہی ہے؟",
                   "ٹھیک ہے، ابھی کچھ ٹھیک کرنے کی ضرورت نہیں۔ بس بتائیں، آج کا دن کیسا گزرا؟"],
        "crisis_stay": ["میں یہیں ہوں اور سن رہی ہوں۔ اچھے لفظ ڈھونڈنے کی ضرورت نہیں۔ اس وقت سب سے بھاری کیا لگ رہا ہے؟",
                   "اتنا بوجھ اتنی دیر تک کسی کو بھی تھکا دے گا۔ آرام سے بتائیں، سب سے پہلے کون سی بات یہاں رکھنا چاہیں گے؟"],
        "crisis_unsafe": ["سچ بتانے کا شکریہ۔ براہ کرم اس وقت اکیلے نہ رہیں: جس پر بھروسہ ہو اس کے پاس جائیں اور اسے وہی بتائیں جو آپ نے مجھے بتایا، اور جس چیز سے خود کو نقصان ہو سکتا ہو اسے خود سے دور کر دیں۔ کیا آپ ابھی یہ کر سکتے ہیں؟",
                          "مجھے آپ کی فکر ہے، اور میں ایک پروگرام ہوں، اس لیے آپ کے پاس نہیں آ سکتی، مگر کوئی انسان آ سکتا ہے۔ براہ کرم ابھی ایک کال کریں، یا اپنا فون قریب موجود کسی شخص کو دے دیں کہ وہ یہ پڑھ لے۔ آپ کے سب سے قریب کون ہے؟"],
        "crisis_other_unsafe": ["پھر ابھی فوراً مدد چاہیے۔ 1122 یا مقامی ایمرجنسی نمبر پر کال کریں اور مدد پہنچنے تک ان کے ساتھ رہیں، بشرطیکہ آپ خود محفوظ ہوں۔ آپ کو یہ اکیلے نہیں سنبھالنا۔"],
        "crisis_checkin": ["یہ سن کر سکون ہوا۔ آج رات کچھ دیر کون آپ کے ساتھ بیٹھ سکتا ہے یا فون پر بات کر سکتا ہے؟ آپ مجھ سے بھی بات جاری رکھ سکتے ہیں، اس بارے میں یا کسی بھی بارے میں۔"],
        "crisis_other": ["یہ بات اکیلے سنبھالنا آسان نہیں، اور آپ کا ان کی فکر کرنا بہت معنی رکھتا ہے۔ ہو سکے تو ان کے ساتھ رہیں، سکون سے سیدھا پوچھیں کہ کیا وہ خودکشی کا سوچ رہے ہیں (پوچھنے سے یہ خیال پیدا نہیں ہوتا)، اور اسے راز رکھنے کا وعدہ نہ کریں۔ کیا وہ اس وقت محفوظ ہیں؟"],
        "agree_ack": ["ٹھیک ہے، یہی بہتر رہے گا۔", "اچھا فیصلہ ہے۔", "اچھا لگا کہ یہ آپ کو ٹھیک لگا۔"],
        "acknowledge": ["ٹھیک ہے۔", "جی، آرام سے۔", "اچھا، جب چاہیں بات جاری رکھیں۔"],
        "thanks_reply": ["کوئی بات نہیں۔", "خوشی ہوئی۔"],
        "disagree_ack": ["ٹھیک ہے، شاید میں نے غلط سمجھا۔ آپ کے لیے کیا بہتر رہے گا؟",
                         "اچھا، پھر ایسا نہیں ہے۔ آپ اسے کیسے دیکھتے ہیں؟"],
        "state": {
            "tired": ["یہ بہت تھکا دینے والا لگتا ہے۔", "اتنی تھکن میں سب کچھ مشکل لگتا ہے۔"],
            "sleep": ["لگتا ہے جسم کو آرام چاہیے۔", "نیند اس وقت سب سے ضروری لگتی ہے۔"],
            "hungry": ["بھوک میں سب کچھ مشکل لگتا ہے۔"],
            "unwell": ["افسوس ہے کہ آپ کی طبیعت ٹھیک نہیں۔", "یہ تکلیف دہ لگتا ہے۔"],
            "busy": ["آپ پر واقعی بہت کام ہے۔"],
        },
        "listening": ["جی، بتائیں، میں سن رہی ہوں۔", "میں سن رہی ہوں، آرام سے بتائیں۔"],
        "greet": {"greeting": ["ہیلو!"], "salam": ["وعلیکم السلام!"]},
        "greet_ask": ["آج آپ کیسے ہیں؟", "آج آپ کے ذہن میں کیا ہے؟"],
        "how_are_you": ["پوچھنے کا شکریہ، میں یہاں ہوں اور سننے کے لیے تیار ہوں۔ آپ سنائیں، آپ کیسے ہیں؟"],
        "about": {
            "identity": ["میں ECHON ہوں، ایک سننے والا اسسٹنٹ۔ میں انسان نہیں بلکہ ایک کمپیوٹر پروگرام ہوں، اور یہ سمجھنے "
                         "کی کوشش کرتی ہوں کہ آپ کیا کہہ رہے ہیں اور کیسے کہہ رہے ہیں۔"],
            "abilities": ["میں آپ کی بات سنتی ہوں، انگریزی، اردو یا دونوں ملا کر، اور یہ بھی کہ آپ کیسے کہہ رہے ہیں، اور آپ "
                          "کے احساسات کے مطابق جواب دیتی ہوں۔ میں معلومات تلاش نہیں کر سکتی۔"],
            "languages": ["جی ہاں۔ میں انگریزی، اردو رسم الخط میں اردو، انگریزی حروف میں لکھی اردو، اور انگریزی اور اردو "
                          "کا ملا جلا انداز سمجھ سکتی ہوں۔"],
        },
        "closing": ["ٹھیک ہے، اپنا خیال رکھیں۔ جب چاہیں دوبارہ بات کر لیں۔", "اچھا، پھر بات ہو گی۔"],
        "explain": {
            "advice": ["میرا مطلب تھا کہ سب کچھ ایک ساتھ ٹھیک کرنے کے بجائے آج کے لیے ایک چھوٹا اور واضح کام چن لیں۔ آپ کو "
                       "کیا قابلِ عمل لگتا ہے؟"],
            "lookup": ["میرا مطلب تھا کہ میں ابھی معلومات تلاش نہیں کر سکتی، اس لیے اس کا صحیح جواب نہیں دے سکتی۔ لیکن اگر "
                       "آپ چاہیں تو ہم مل کر سوچ سکتے ہیں۔"],
            "default": ["میرا مطلب بس یہ تھا کہ میں سمجھنا چاہتی ہوں کہ آپ کے ساتھ کیا ہو رہا ہے۔ اپنے الفاظ میں بتائیں، جو "
                        "بھی اہم لگے۔"],
        },
        "answer_topic": ["میں ابھی {topic} کے بارے میں معلومات تلاش نہیں کر سکتی، اس لیے اس کا قابلِ بھروسہ جواب نہیں دے سکتی۔ اگر آپ بتائیں کہ آپ کو کیا معلوم ہے تو ہم مل کر سوچ سکتے ہیں۔",
                         "میں {topic} کے بارے میں بھی معلومات تلاش نہیں کر سکتی، اس لیے اندازہ نہیں لگانا چاہتی۔ آپ نے اس کے بارے میں اب تک کیا پڑھا یا سنا ہے؟"],
        "advice_topic": ["آئیں سوچتے ہیں کہ {topic} کے بارے میں کیا کیا جا سکتا ہے۔ پہلے یہ طے کریں کہ اصل میں کیا بدلنا "
                         "ہے، پھر آج کے لیے ایک چھوٹا قدم چنیں۔ اب تک آپ نے کیا آزمایا ہے؟"],
        "clarified": {"topic": ["وضاحت کا شکریہ۔ {topic} کے ساتھ کیا ہو رہا ہے؟"],
                      "plain": ["وضاحت کا شکریہ۔ ذرا اور بتائیں آپ کا کیا مطلب تھا۔"]},
        "thread_ack": ["اچھا، تو یہ بات بھی اسی سے جڑی ہے۔", "اچھا، تو یہ بھی اس کا حصہ ہے۔"],
        "thread_ask": ["اس کا آپ پر کیا اثر ہو رہا ہے؟", "اس میں سب سے زیادہ کیا چیز بوجھ لگتی ہے؟"],
        "still": ["افسوس ہے کہ ابھی بھی اتنا بوجھل ہے۔ کیا پہلے سے کچھ بدلا ہے، یا ویسا ہی لگ رہا ہے؟"],
        "contrast": ["تو سب کچھ اتنا آسان بھی نہیں لگا۔ وہ حصہ کیسا لگا؟"],
        "own_plan": {"decided": ["اچھا منصوبہ لگتا ہے۔ آپ کے لیے نیک تمنائیں۔"],
                     "tentative": ["یہ ایک اچھا قدم لگتا ہے۔ آپ کیسے شروع کریں گے؟"]},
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
            "neutral": ["Is ke baare mein kuch aur batayein?", "Aap ko is baare mein kaisa lag raha hai?"],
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
        "clarify_uncertain": ["Main aap ki baat theek se samajhna chahti hoon. Aap is baare mein kaisa mehsoos kar rahe hain?"],
        "lifted": ["Lagta hai dil pehle se kuch halka hai. Kis cheez se farq para?"],
        "comfort": ["Yeh baat baar baar zehan mein aana samajh aata hai, yeh aap ke liye ahem hai."],
        "offer": ["Kya hum mil kar ek chhota sa agla qadam sochein?",
                  "Kya aap kuch mashware chahenge, ya abhi sirf baat karna chahenge?"],
        "advice": ['Aayein mil kar agle qadam sochte hain. Pehle yeh tay karein ke asal mein kya badalna hai, phir aaj ke liye ek chhota qadam chunein. Ab tak aap ko kya maloom hai?'],
        "clarify_positive_words": ['Aap ke alfaaz to positive lag rahe hain, lekin aap ki aawaz thori dheemi si lag rahi hai. Ho sakta hai main ghalat samajh rahi hoon, aap kaisa mehsoos kar rahe hain?'],
        "clarify_upbeat": ['Jo aap bata rahe hain woh mayoos-kun lagta hai, lekin aap ki aawaz kaafi khush lag rahi hai. Shayad main ghalat samajh rahi hoon, aap is baare mein kaisa mehsoos kar rahe hain?'],
        "accept_clarification": ['Batane ka shukriya, main aap ki baat maanti hoon.'],
        "answer_question": ["Acha sawal hai. Main abhi maloomat talash nahi kar sakti, lekin hum mil kar soch sakte hain. Aap ko is baare mein pehle se kya maloom hai?"],
        "planning": ["Lagta hai do kaamon mein se ek chunna hai. Pehle us kaam se shuru karein jis ki deadline qareeb hai, phir ek chhota aur wazeh agla qadam tay karein."],
        "crisis": ["Acha kiya ke aap ne mujhe bataya, aur mujhe bohat afsos hai ke takleef itni zyada hai. Aap ahem hain. Itna shadeed dard bhi kam ho sakta hai, chahe abhi aisa na lage, aur aap ko yeh akele nahi sehna. Kya aap is waqt mehfooz hain?",
                   "Mujh par bharosa karne ka shukriya. Main is baat ko sanjeedgi se le rahi hoon, na koi jaldi hai na koi ilzaam. Is waqt kisi ko aap ke saath hona chahiye. Kya abhi aap khud ko mehfooz samajhte hain?"],
        "crisis_comfort": ["Mujhe bohat afsos hai ke baat itni bhaari ho gayi hai. Insaan ek din mein yahan tak nahi pohanchta, lagta hai aap bohat dair se sab kuch akele sambhal rahe hain. Yahan aap ko mazboot banne ki zaroorat nahi. Aap ka matlab yeh hai ke abhi sab kuch had se zyada hai, ya zindagi khatam karne ke khayal bhi aate hain? Jo bhi ho, aap mujhe bata sakte hain.",
                   "Acha kiya ke aap ne yeh keh diya, chup chaap sehte rehna bohat mushkil hota hai. Aisa mehsoos karne ka matlab yeh nahi ke aap mein koi kami hai. Seedha pooch rahi hoon kyunke jawab ahem hai: kya yeh sab ki thakan hai, ya zindagi khatam karne ke khayal bhi aa rahe hain?"],
        "crisis_listen": ["Batane ka shukriya. Sukoon hua ke woh baat nahi, lekin itni thakan ke saath jeena bhi bohat mushkil hai. Aaj kal sab se zyada kya cheez thaka rahi hai?",
                   "Theek hai, abhi kuch theek karne ki zaroorat nahi. Bas batayein, aaj ka din kaisa guzra?"],
        "crisis_stay": ["Main yahin hoon aur sun rahi hoon. Ache lafz dhoondne ki zaroorat nahi. Is waqt sab se bhaari kya lag raha hai?",
                   "Itna bojh itni dair tak kisi ko bhi thaka de ga. Aaram se batayein, sab se pehle kaun si baat yahan rakhna chahenge?"],
        "crisis_unsafe": ["Sach batane ka shukriya. Baraye meherbani is waqt akele na rahein: jis par bharosa ho us ke paas jayein aur use wohi batayein jo aap ne mujhe bataya, aur jis cheez se khud ko nuqsan ho sakta ho use khud se door kar dein. Kya aap abhi yeh kar sakte hain?",
                          "Mujhe aap ki fikr hai, aur main ek program hoon, is liye aap ke paas nahi aa sakti, magar koi insaan aa sakta hai. Baraye meherbani abhi ek call karein, ya apna phone qareeb mojood kisi shakhs ko de dein ke woh yeh parh le. Aap ke sab se qareeb kaun hai?"],
        "crisis_other_unsafe": ["Phir abhi foran madad chahiye. 1122 ya local emergency number par call karein aur madad pohanchne tak un ke saath rahein, agar aap khud mehfooz hain. Aap ko yeh akele nahi sambhalna."],
        "crisis_checkin": ["Yeh sun kar sukoon hua. Aaj raat kuch der kaun aap ke saath baith sakta hai ya phone par baat kar sakta hai? Aap mujh se bhi baat jaari rakh sakte hain, is baare mein ya kisi bhi baare mein."],
        "crisis_other": ["Yeh baat akele sambhalna aasan nahi, aur aap ka un ki fikr karna bohat maayne rakhta hai. Ho sake to un ke saath rahein, sukoon se seedha poochein ke kya woh khudkushi ka soch rahe hain (poochne se yeh khayal paida nahi hota), aur ise raaz rakhne ka waada na karein. Kya woh is waqt mehfooz hain?"],
        "agree_ack": ["Theek hai, yehi behtar rahega.", "Acha faisla hai.", "Acha laga ke yeh aap ko theek laga."],
        "acknowledge": ["Theek hai.", "Ji, aaram se.", "Acha, jab chahein baat jaari rakhein."],
        "thanks_reply": ["Koi baat nahi.", "Khushi hui."],
        "disagree_ack": ["Theek hai, shayad main ne ghalat samjha. Aap ke liye kya behtar rahega?",
                         "Acha, phir aisa nahi hai. Aap ise kaise dekhte hain?"],
        "state": {
            "tired": ["Yeh bohat thaka dene wala lagta hai.", "Itni thakan mein sab kuch mushkil lagta hai."],
            "sleep": ["Lagta hai jism ko aaram chahiye.", "Neend is waqt sab se zaroori lagti hai."],
            "hungry": ["Bhook mein sab kuch mushkil lagta hai."],
            "unwell": ["Afsos hai ke aap ki tabiyat theek nahi.", "Yeh takleef deh lagta hai."],
            "busy": ["Aap par waqai bohat kaam hai."],
        },
        "listening": ["Ji, batayein, main sun rahi hoon.", "Main sun rahi hoon, aaram se batayein."],
        "greet": {"greeting": ["Hello!"], "salam": ["Wa alaikum assalam!"]},
        "greet_ask": ["Aaj aap kaise hain?", "Aaj aap ke zehan mein kya hai?"],
        "how_are_you": ["Poochne ka shukriya, main yahan hoon aur sunne ke liye tayyar hoon. Aap sunayein, aap kaise hain?"],
        "about": {
            "identity": ["Main ECHON hoon, ek listening assistant. Main insaan nahi, ek computer program hoon, aur "
                         "samajhne ki koshish karti hoon ke aap kya keh rahe hain aur kaise keh rahe hain."],
            "abilities": ["Main aap ki baat sunti hoon, English, Urdu ya dono mila kar, aur yeh bhi ke aap kaise keh "
                          "rahe hain, aur aap ke ehsasaat ke mutabiq jawab deti hoon. Main maloomat talash nahi kar sakti."],
            "languages": ["Ji haan. Main English, Urdu script mein Urdu, English huroof mein likhi Urdu, aur English aur "
                          "Urdu ka mila jula andaaz samajh sakti hoon."],
        },
        "closing": ["Theek hai, apna khayal rakhein. Jab chahein dobara baat kar lein.", "Acha, phir baat hogi."],
        "explain": {
            "advice": ["Mera matlab tha ke sab kuch ek saath theek karne ke bajaye aaj ke liye ek chhota aur wazeh kaam "
                       "chun lein. Aap ko kya mumkin lagta hai?"],
            "lookup": ["Mera matlab tha ke main abhi maloomat talash nahi kar sakti, is liye is ka sahi jawab nahi de "
                       "sakti. Lekin agar aap chahein to hum mil kar soch sakte hain."],
            "default": ["Mera matlab bas yeh tha ke main samajhna chahti hoon ke aap ke saath kya ho raha hai. Apne "
                        "alfaaz mein batayein, jo bhi ahem lage."],
        },
        "answer_topic": ["Main abhi {topic} ke baare mein maloomat talash nahi kar sakti, is liye is ka pakka jawab nahi de sakti. Agar aap batayein ke aap ko kya maloom hai to hum mil kar soch sakte hain.",
                         "Main {topic} ke baare mein bhi maloomat talash nahi kar sakti, is liye andaza nahi lagana chahti. Aap ne is ke baare mein ab tak kya parha ya suna hai?"],
        "advice_topic": ["Aayein sochte hain ke {topic} ke baare mein kya kiya ja sakta hai. Pehle yeh tay karein ke "
                         "asal mein kya badalna hai, phir aaj ke liye ek chhota qadam chunein. Ab tak aap ne kya aazmaya hai?"],
        "clarified": {"topic": ["Wazahat ka shukriya. {topic} ke saath kya ho raha hai?"],
                      "plain": ["Wazahat ka shukriya. Thora aur batayein aap ka kya matlab tha."]},
        "thread_ack": ["Acha, to yeh baat bhi usi se judi hai.", "Acha, to yeh bhi is ka hissa hai."],
        "thread_ask": ["Is ka aap par kya asar ho raha hai?", "Is mein sab se zyada kya cheez bojh lagti hai?"],
        "still": ["Afsos hai ke abhi bhi itna bhaari hai. Kya pehle se kuch badla hai, ya waisa hi lag raha hai?"],
        "contrast": ["To sab kuch itna asaan bhi nahi laga. Woh hissa kaisa laga?"],
        "own_plan": {"decided": ["Acha plan lagta hai. Aap ke liye dua hai."],
                     "tentative": ["Yeh ek acha qadam lagta hai. Aap kaise shuru karenge?"]},
        "empty": ["Aawaz saaf sunai nahi di. Baraye meherbani dobara koshish karein."],
    },
    "code_switched_roman": {
        "reflect": {
            "happy": ["Yeh sun kar really acha laga.", "Lagta hai yeh aap ke liye bohat happy moment hai."],
            "sad": ["Yeh sach mein bohat heavy lag raha hai.", "Lagta hai yeh baat aap ke dil par weigh kar rahi hai."],
            "angry": ["Yeh really frustrating lagta hai.", "Makes sense ke is baat par aap upset hain."],
            "fearful": ["Yeh baat worrying lagti hai.", "Lagta hai abhi bohat kuch uncertain hai."],
            "disgust": ["Yeh really unpleasant lagta hai.", "Yeh bilkul okay nahi lagta."],
            "neutral": ["Okay, samajh gayi.", "Got it."],
        },
        "ask": {
            "happy": ["Is mein sab se best part kya laga?", "Jab yeh hua to kaisa feel hua?"],
            "sad": ["Kya aap thora aur share karna chahenge ke kya hua?", "Sab se hard part kya raha?"],
            "angry": ["Kya hua tha?", "Sab se zyada kis baat ne bother kiya?"],
            "fearful": ["Abhi sab se zyada worry kis baat ki hai?", "Ab tak aap ko is baare mein kya pata hai?"],
            "disgust": ["Kya hua tha?", "Aap ne us situation ko kaise handle kiya?"],
            "neutral": ["Is ke baare mein thora aur batayein?", "Aap ko is baare mein kaisa feel ho raha hai?"],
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
        "clarify_uncertain": ["Main aap ko theek se samajhna chahti hoon. Aap is baare mein kaisa feel kar rahe hain?"],
        "lifted": ["Lagta hai mood pehle se thora lighter hai. Kis cheez se farq para?"],
        "comfort": ["Yeh baat baar baar mind mein aana makes sense, yeh aap ke liye important hai."],
        "offer": ["Kya hum saath mein ek small next step sochein?",
                  "Kya aap kuch ideas chahenge, ya abhi sirf baat karna chahenge?"],
        "advice": ["Let's figure out next steps together. Pehle decide karein ke exactly kya change karna hai, phir aaj ke liye ek small step choose karein. Ab tak aap ko kya pata hai?"],
        "clarify_positive_words": ['Aap ke words to positive lag rahe hain, lekin aap ki voice thori low lag rahi hai. I might be wrong, lekin aap kaisa feel kar rahe hain?'],
        "clarify_upbeat": ['Jo aap bata rahe hain woh disappointing lagta hai, lekin aap ki voice kaafi upbeat lag rahi hai. Shayad main galat hoon, aap is baare mein kaisa feel kar rahe hain?'],
        "accept_clarification": ['Thanks for telling me, main aap ki baat maanti hoon.'],
        "answer_question": ["Good question. Main abhi cheezein look up nahi kar sakti, lekin hum saath mein soch sakte hain. Aap ko is baare mein pehle se kya pata hai?"],
        "planning": ["It sounds like you are choosing between two tasks. Pehle jis ki deadline qareeb ho us se start karein, phir ek small, clear next step decide kar lein."],
        "crisis": ["Thank you for telling me, aur I'm so sorry ke yeh itna hurt kar raha hai. Aap matter karte hain. Itna strong pain bhi kam ho sakta hai, chahe abhi aisa na lage, aur aap ko yeh akele nahi sehna. Kya aap is waqt safe hain?",
                   "Mujh par trust karne ka shukriya. Main isay seriously le rahi hoon, na koi jaldi hai na koi judgement. Is waqt kisi ko aap ke saath hona chahiye. Kya abhi aap safe feel kar rahe hain?"],
        "crisis_comfort": ["I'm so sorry ke baat itni heavy ho gayi hai. Koi ek din mein yahan tak nahi pohanchta, lagta hai aap bohat time se sab kuch akele handle kar rahe hain. Yahan aap ko strong banne ki zaroorat nahi. Aap ka matlab yeh hai ke abhi sab kuch too much hai, ya zindagi khatam karne ke thoughts bhi aate hain? Jo bhi ho, aap mujhe bata sakte hain.",
                   "Acha kiya ke aap ne yeh keh diya, chup chaap carry karna bohat mushkil hota hai. Aisa feel karne ka matlab yeh nahi ke aap mein koi kami hai. Directly pooch rahi hoon kyunke answer important hai: kya yeh sab ki thakan hai, ya zindagi khatam karne ke thoughts bhi aa rahe hain?"],
        "crisis_listen": ["Batane ka shukriya. Relief hua ke woh baat nahi, lekin itna exhausted rehna bhi bohat mushkil hai. Aaj kal sab se zyada kya cheez drain kar rahi hai?",
                   "Okay, abhi kuch fix karne ki zaroorat nahi. Bas batayein, aaj ka din kaisa raha?"],
        "crisis_stay": ["Main yahin hoon aur sun rahi hoon. Perfect words dhoondne ki zaroorat nahi. Is waqt sab se heavy kya lag raha hai?",
                   "Itna weight itni dair tak kisi ko bhi thaka de ga. Take your time, sab se pehle kaun si baat yahan rakhna chahenge?"],
        "crisis_unsafe": ["Honestly batane ka shukriya. Please is waqt akele na rahein: kisi trusted insaan ke paas jayein aur unhe wohi batayein jo aap ne mujhe bataya, aur jis cheez se khud ko hurt kar sakte hain use door rakh dein. Kya aap abhi yeh kar sakte hain?",
                          "Mujhe aap ki fikr hai, aur main ek program hoon, is liye aap ke paas nahi aa sakti, magar koi insaan aa sakta hai. Please abhi ek call karein, ya apna phone paas kisi ko de dein ke woh yeh parh le. Aap ke sab se close kaun hai?"],
        "crisis_other_unsafe": ["Phir abhi foran help chahiye. 1122 ya local emergency number par call karein aur help aane tak un ke saath rahein, agar aap khud safe hain. Aap ko yeh akele handle nahi karna."],
        "crisis_checkin": ["Yeh sun kar relief hua. Aaj raat kaun aap ke saath baith sakta hai ya phone par reh sakta hai? Aap mujh se bhi baat continue kar sakte hain, is baare mein ya kisi bhi cheez ke baare mein."],
        "crisis_other": ["Yeh akele carry karna bohat mushkil hai, aur aap ka un ki fikr karna matter karta hai. Ho sake to un ke saath rahein, calmly aur directly poochein ke kya woh suicide ka soch rahe hain (poochne se yeh khayal paida nahi hota), aur ise secret rakhne ka promise na karein. Kya woh is waqt safe hain?"],
        "agree_ack": ["Theek hai, sounds like a plan.", "Good call, yehi behtar rahega.", "Acha laga ke yeh aap ko right laga."],
        "acknowledge": ["Okay.", "Sure, aaram se.", "Okay, jab chahein continue karein."],
        "thanks_reply": ["You're welcome.", "Koi baat nahi."],
        "disagree_ack": ["Fair enough, shayad main ne ghalat samjha. Aap ke liye kya better rahega?",
                         "Okay, phir aisa nahi hai. Aap ise kaise dekhte hain?"],
        "state": {
            "tired": ["Yeh really draining lagta hai.", "Itni thakan mein sab kuch hard lagta hai."],
            "sleep": ["Lagta hai body ko rest chahiye.", "Neend is waqt top priority lagti hai."],
            "hungry": ["Bhook mein sab kuch harder lagta hai."],
            "unwell": ["Sorry ke aap ki tabiyat theek nahi.", "Yeh uncomfortable lagta hai."],
            "busy": ["Aap ki plate par waqai bohat kuch hai."],
        },
        "listening": ["Ji, batayein, I'm listening.", "Main sun rahi hoon, aaram se batayein."],
        "greet": {"greeting": ["Hi!", "Hello!"], "salam": ["Wa alaikum assalam!"]},
        "greet_ask": ["Aaj aap kaise hain?", "Aaj aap ke mind mein kya hai?"],
        "how_are_you": ["Thanks for asking, main yahan hoon aur sunne ke liye ready hoon. Aap batayein, aap kaise hain?"],
        "about": {
            "identity": ["Main ECHON hoon, ek listening assistant. Main human nahi, ek computer program hoon, aur "
                         "samajhne ki koshish karti hoon ke aap kya keh rahe hain aur kaise."],
            "abilities": ["Main aap ki baat sunti hoon, English, Urdu ya mix mein, aur aap ki voice bhi, aur aap ke mood "
                          "ke hisaab se respond karti hoon. Main information look up nahi kar sakti."],
            "languages": ["Ji haan. Main English, Urdu script, Roman Urdu, aur English-Urdu mix sab samajh sakti hoon."],
        },
        "closing": ["Okay, apna khayal rakhein. Jab chahein dobara baat kar lein.", "Theek hai, talk to you later."],
        "explain": {
            "advice": ["Mera matlab tha ke sab kuch ek saath fix karne ke bajaye aaj ke liye ek small, clear step choose "
                       "kar lein. Aap ko kya manageable lagta hai?"],
            "lookup": ["Mera matlab tha ke main abhi information look up nahi kar sakti, is liye proper answer nahi de "
                       "sakti. Lekin agar aap chahein to hum saath mein soch sakte hain."],
            "default": ["Mera matlab bas yeh tha ke main samajhna chahti hoon ke aap ke saath kya ho raha hai. Apne words "
                        "mein batayein, jo bhi important lage."],
        },
        "answer_topic": ["Main abhi {topic} ke baare mein info look up nahi kar sakti, is liye reliable answer nahi de sakti. Aap ko jo pata hai woh batayein, hum saath mein soch sakte hain.",
                         "Main {topic} ke baare mein bhi look up nahi kar sakti, to guess nahi karna chahti. Aap ne ab tak is ke baare mein kya parha ya suna hai?"],
        "advice_topic": ["Chalein sochte hain ke {topic} ke baare mein kya ho sakta hai. Pehle decide karein ke exactly "
                         "kya change karna hai, phir aaj ke liye ek small step choose karein. Ab tak aap ne kya try kiya hai?"],
        "clarified": {"topic": ["Thanks for clarifying. {topic} ke saath kya ho raha hai?"],
                      "plain": ["Thanks for clarifying. Thora aur batayein aap ka kya matlab tha."]},
        "thread_ack": ["Acha, to yeh bhi usi baat ka part hai.", "Acha, to yeh bhi is ka part hai."],
        "thread_ask": ["Is ka aap par kya effect ho raha hai?", "Is mein sab se zyada kya cheez heavy lagti hai?"],
        "still": ["Sorry ke abhi bhi itna heavy hai. Kya pehle se kuch change hua hai, ya same lag raha hai?"],
        "contrast": ["To sab kuch itna easy bhi nahi tha. Woh part kaisa laga?"],
        "own_plan": {"decided": ["Good plan lagta hai. Good luck!"],
                     "tentative": ["Yeh ek acha step lagta hai. Aap kaise start karenge?"]},
        "empty": ["Aawaz clear nahi aayi. Please dobara try karein."],
    },
    "code_switched": {
        "reflect": {
            "happy": ["یہ سن کر really اچھا لگا۔", "لگتا ہے یہ آپ کے لیے happy moment ہے۔"],
            "sad": ["یہ واقعی بہت heavy لگ رہا ہے۔", "لگتا ہے یہ بات دل پر اثر کر رہی ہے۔"],
            "angry": ["یہ واقعی frustrating لگتا ہے۔", "اس بات پر آپ کا upset ہونا سمجھ آتا ہے۔"],
            "fearful": ["یہ بات worrying لگتی ہے۔", "لگتا ہے ابھی بہت کچھ uncertain ہے۔"],
            "disgust": ["یہ really unpleasant لگتا ہے۔", "یہ بالکل okay نہیں لگتا۔"],
            "neutral": ["اچھا، got it۔", "سمجھ گئی، okay۔"],
        },
        "ask": {
            "happy": ["اس میں آپ کو best part کیا لگا؟", "جب یہ ہوا تو آپ کو کیسا feel ہوا؟"],
            "sad": ["کیا آپ بتانا چاہیں گے کہ کیا ہوا؟", "سب سے hard part کیا تھا؟"],
            "angry": ["کیا ہوا تھا؟", "سب سے زیادہ کس بات نے bother کیا؟"],
            "fearful": ["ابھی سب سے زیادہ worry کس بات کی ہے؟", "اب تک آپ کو کیا پتا ہے؟"],
            "disgust": ["کیا ہوا تھا؟", "آپ نے اس situation کو کیسے handle کیا؟"],
            "neutral": ["اس کے بارے میں تھوڑا اور بتائیں؟", "آپ کو اس بارے میں کیسا feel ہو رہا ہے؟"],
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
        "clarify_masking": ["آپ کے الفاظ okay لگ رہے ہیں، لیکن آواز کچھ heavy لگ رہی ہے۔ کیا میں غلط سمجھ رہی ہوں؟"],
        "clarify_words_heavier": ["آپ نے سکون سے کہا، لیکن بات hard لگتی ہے۔ آپ اس سے کیسے cope کر رہے ہیں؟"],
        "clarify_uncertain": ["میں آپ کی بات سمجھنا چاہتی ہوں۔ آپ اس بارے میں کیسا feel کر رہے ہیں؟"],
        "lifted": ["لگتا ہے mood پہلے سے lighter ہے۔ کس چیز سے فرق پڑا؟"],
        "comfort": ["اس بات کا بار بار ذہن میں آنا makes sense، یہ آپ کے لیے اہم ہے۔"],
        "offer": ["کیا ہم مل کر ایک small next step سوچیں؟",
                  "کیا آپ کچھ ideas چاہیں گے یا ابھی صرف بات کرنا چاہیں گے؟"],
        "advice": ["Let's figure out next steps together۔ پہلے طے کریں کیا بدلنا ہے، پھر آج کے لیے ایک چھوٹا قدم چنیں۔"],
        "clarify_positive_words": ["آپ کے الفاظ positive ہیں، مگر آواز کچھ دھیمی لگ رہی ہے۔ I might be wrong—آپ کیسا محسوس کر رہے ہیں؟"],
        "clarify_upbeat": ["بات disappointing لگتی ہے، مگر آواز upbeat ہے۔ شاید میں غلط سمجھ رہی ہوں—آپ کیسا محسوس کر رہے ہیں؟"],
        "accept_clarification": ["Thanks for telling me، میں آپ کی بات مانتی ہوں۔"],
        "answer_question": ["Good question۔ میں ابھی معلومات تلاش نہیں کر سکتی، مگر ہم ساتھ سوچ سکتے ہیں۔"],
        "planning": ["It sounds like دو کاموں میں سے ایک چننا ہے۔ قریب deadline والے کام سے شروع کریں۔"],
        "crisis": ["Thank you for telling me، اور مجھے بہت افسوس ہے کہ یہ اتنا hurt کر رہا ہے۔ آپ اہم ہیں۔ اتنا شدید درد بھی کم ہو سکتا ہے، چاہے ابھی ایسا نہ لگے، اور آپ کو یہ اکیلے نہیں سہنا۔ کیا آپ اس وقت safe ہیں؟",
                   "مجھ پر trust کرنے کا شکریہ۔ میں اسے seriously لے رہی ہوں، نہ کوئی جلدی ہے نہ کوئی judgement۔ اس وقت کسی کو آپ کے ساتھ ہونا چاہیے۔ کیا ابھی آپ safe feel کر رہے ہیں؟"],
        "crisis_comfort": ["I'm so sorry، بات بہت heavy ہو گئی ہے۔ کوئی ایک دن میں یہاں تک نہیں پہنچتا، لگتا ہے آپ بہت دیر سے سب کچھ اکیلے handle کر رہے ہیں۔ یہاں آپ کو strong بننے کی ضرورت نہیں۔ آپ کا مطلب یہ ہے کہ ابھی سب کچھ too much ہے، یا زندگی ختم کرنے کے thoughts بھی آتے ہیں؟ جو بھی ہو، آپ مجھے بتا سکتے ہیں۔",
                   "اچھا کیا کہ آپ نے یہ کہہ دیا، چپ چاپ carry کرنا بہت مشکل ہوتا ہے۔ ایسا feel کرنے کا مطلب یہ نہیں کہ آپ میں کوئی کمی ہے۔ سیدھا پوچھ رہی ہوں کیونکہ جواب important ہے: کیا یہ سب کی تھکن ہے، یا زندگی ختم کرنے کے thoughts بھی آ رہے ہیں؟"],
        "crisis_listen": ["بتانے کا شکریہ۔ Relief ہوا کہ وہ بات نہیں، لیکن اتنا exhausted رہنا بھی بہت مشکل ہے۔ آج کل سب سے زیادہ کیا چیز drain کر رہی ہے؟",
                   "Okay، ابھی کچھ fix کرنے کی ضرورت نہیں۔ بس بتائیں، آج کا دن کیسا رہا؟"],
        "crisis_stay": ["میں یہیں ہوں اور سن رہی ہوں۔ Perfect لفظ ڈھونڈنے کی ضرورت نہیں۔ اس وقت سب سے heavy کیا لگ رہا ہے؟",
                   "اتنا weight اتنی دیر تک کسی کو بھی تھکا دے گا۔ Take your time، سب سے پہلے کون سی بات یہاں رکھنا چاہیں گے؟"],
        "crisis_unsafe": ["Honestly بتانے کا شکریہ۔ Please اس وقت اکیلے نہ رہیں: کسی trusted انسان کے پاس جائیں اور انہیں وہی بتائیں جو آپ نے مجھے بتایا، اور جس چیز سے خود کو نقصان ہو سکتا ہو اسے دور رکھ دیں۔ کیا آپ ابھی یہ کر سکتے ہیں؟",
                          "مجھے آپ کی فکر ہے، اور میں ایک program ہوں، اس لیے آپ کے پاس نہیں آ سکتی، مگر کوئی انسان آ سکتا ہے۔ Please ابھی ایک call کریں، یا اپنا phone پاس کسی کو دے دیں کہ وہ یہ پڑھ لے۔ آپ کے سب سے قریب کون ہے؟"],
        "crisis_other_unsafe": ["پھر ابھی فوراً help چاہیے۔ 1122 یا local emergency number پر call کریں اور help آنے تک ان کے ساتھ رہیں، اگر آپ خود safe ہیں۔ آپ کو یہ اکیلے handle نہیں کرنا۔"],
        "crisis_checkin": ["یہ سن کر relief ہوا۔ آج رات کون آپ کے ساتھ بیٹھ سکتا ہے یا phone پر رہ سکتا ہے؟ آپ مجھ سے بھی بات continue کر سکتے ہیں۔"],
        "crisis_other": ["یہ بات اکیلے carry کرنا بہت مشکل ہے، اور آپ کا ان کی فکر کرنا matter کرتا ہے۔ ہو سکے تو ان کے ساتھ رہیں، سکون سے directly پوچھیں کہ کیا وہ suicide کا سوچ رہے ہیں (پوچھنے سے یہ خیال پیدا نہیں ہوتا)، اور اسے secret رکھنے کا promise نہ کریں۔ کیا وہ اس وقت safe ہیں؟"],
        "agree_ack": ["ٹھیک ہے، sounds like a plan۔", "Good call، یہی بہتر رہے گا۔", "اچھا لگا کہ یہ آپ کو right لگا۔"],
        "acknowledge": ["Okay۔", "Sure، آرام سے۔", "Okay، جب چاہیں continue کریں۔"],
        "thanks_reply": ["You're welcome۔", "کوئی بات نہیں، anytime۔"],
        "disagree_ack": ["Fair enough، شاید میں نے غلط سمجھا۔ آپ کے لیے کیا better رہے گا؟",
                         "Okay، پھر ایسا نہیں ہے۔ آپ اسے کیسے دیکھتے ہیں؟"],
        "state": {
            "tired": ["یہ really draining لگتا ہے۔", "اتنی تھکن میں سب کچھ hard لگتا ہے۔"],
            "sleep": ["لگتا ہے body کو rest چاہیے۔", "نیند اس وقت top priority لگتی ہے۔"],
            "hungry": ["بھوک میں سب کچھ harder لگتا ہے۔"],
            "unwell": ["Sorry کہ آپ کی طبیعت ٹھیک نہیں۔", "یہ uncomfortable لگتا ہے۔"],
            "busy": ["آپ کی plate پر واقعی بہت کچھ ہے۔"],
        },
        "listening": ["جی، بتائیں، I'm listening۔", "میں سن رہی ہوں، آرام سے بتائیں۔"],
        "greet": {"greeting": ["Hi!", "Hello!"], "salam": ["وعلیکم السلام!"]},
        "greet_ask": ["آج آپ کیسے ہیں؟", "آج آپ کے mind میں کیا ہے؟"],
        "how_are_you": ["Thanks for asking، میں یہاں ہوں اور سننے کے لیے ready ہوں۔ آپ بتائیں، آپ کیسے ہیں؟"],
        "about": {
            "identity": ["میں ECHON ہوں، ایک listening assistant۔ میں human نہیں، ایک computer program ہوں، اور سمجھنے کی "
                         "کوشش کرتی ہوں کہ آپ کیا کہہ رہے ہیں اور کیسے۔"],
            "abilities": ["میں آپ کی بات سنتی ہوں، English، اردو یا mix میں، اور آپ کی voice بھی، اور آپ کے mood کے مطابق "
                          "respond کرتی ہوں۔ میں information look up نہیں کر سکتی۔"],
            "languages": ["جی ہاں۔ میں English، اردو script، Roman Urdu، اور English-Urdu mix سب سمجھ سکتی ہوں۔"],
        },
        "closing": ["Okay، اپنا خیال رکھیں۔ جب چاہیں دوبارہ بات کر لیں۔", "ٹھیک ہے، talk to you later۔"],
        "explain": {
            "advice": ["میرا مطلب تھا کہ سب کچھ ایک ساتھ fix کرنے کے بجائے آج کے لیے ایک small، clear step چن لیں۔ آپ کو "
                       "کیا manageable لگتا ہے؟"],
            "lookup": ["میرا مطلب تھا کہ میں ابھی information look up نہیں کر سکتی، اس لیے proper answer نہیں دے سکتی۔ "
                       "لیکن اگر آپ چاہیں تو ہم ساتھ سوچ سکتے ہیں۔"],
            "default": ["میرا مطلب بس یہ تھا کہ میں سمجھنا چاہتی ہوں کہ آپ کے ساتھ کیا ہو رہا ہے۔ اپنے words میں بتائیں، "
                        "جو بھی important لگے۔"],
        },
        "answer_topic": ["میں ابھی {topic} کے بارے میں info look up نہیں کر سکتی، اس لیے reliable جواب نہیں دے سکتی۔ آپ کو جو پتا ہے وہ بتائیں، ہم ساتھ سوچ سکتے ہیں۔",
                         "میں {topic} کے بارے میں بھی look up نہیں کر سکتی، تو guess نہیں کرنا چاہتی۔ آپ نے اب تک اس کے بارے میں کیا پڑھا یا سنا ہے؟"],
        "advice_topic": ["چلیں سوچتے ہیں کہ {topic} کے بارے میں کیا ہو سکتا ہے۔ پہلے طے کریں کیا change کرنا ہے، پھر آج کے "
                         "لیے ایک small step چنیں۔"],
        "clarified": {"topic": ["Thanks for clarifying۔ {topic} کے ساتھ کیا ہو رہا ہے؟"],
                      "plain": ["Thanks for clarifying۔ تھوڑا اور بتائیں آپ کا کیا مطلب تھا۔"]},
        "thread_ack": ["اچھا، تو یہ بھی اسی بات کا part ہے۔", "اچھا، تو یہ بھی اس کا part ہے۔"],
        "thread_ask": ["اس کا آپ پر کیا effect ہو رہا ہے؟", "اس میں سب سے زیادہ کیا چیز heavy لگتی ہے؟"],
        "still": ["Sorry کہ ابھی بھی اتنا heavy ہے۔ کیا پہلے سے کچھ change ہوا ہے، یا same لگ رہا ہے؟"],
        "contrast": ["تو سب کچھ اتنا easy بھی نہیں تھا۔ وہ part کیسا لگا؟"],
        "own_plan": {"decided": ["اچھا plan لگتا ہے۔ Good luck!"],
                     "tentative": ["یہ ایک اچھا step لگتا ہے۔ آپ کیسے start کریں گے؟"]},
        "empty": ["آواز صاف نہیں آئی۔ Please دوبارہ کوشش کریں۔"],
    },
}

# More wordings for the parts used most in long supportive conversations
# (plan step 5). Kept apart from PHRASES so the original banks read as
# before; merged into PHRASES at import time, after the existing wordings.
MORE_WORDINGS = {
    "english": {
        "tentative_reflect": ["That doesn't sound easy.", "That sounds like a lot to deal with.", "Hmm, that sounds tough."],
        "tentative_ask": ["How is it sitting with you?", "What's that been like for you?", "How are you feeling about it?"],
        "answer_topic": ["That one's outside what I can check: I can't look up {topic} right now. If you share what you've found, I can help you make sense of it."],
        "reflect.happy": ["That's really good to hear.", "I'm glad this happened for you."],
        "reflect.sad": ["I'm sorry you're going through this.", "That sounds painful."],
        "reflect.angry": ["I can see why that would make you angry.", "That would wear anyone's patience down."],
        "reflect.fearful": ["It's understandable to feel anxious about this.", "Waiting with this much uncertainty is hard."],
        "reflect.disgust": ["That sounds really off-putting.", "No wonder that bothers you."],
        "reflect.neutral": ["I hear you.", "I see."],
        "ask.happy": ["What made it special for you?", "Who did you share it with?"],
        "ask.sad": ["How are you holding up?", "What would help a little right now?"],
        "ask.angry": ["What would you want to happen instead?", "How have you been handling it so far?"],
        "ask.fearful": ["What would help you feel a bit steadier until then?", "What's the hardest part of the waiting?"],
        "ask.disgust": ["What would you like to do about it?", "Has it happened before?"],
        "ask.neutral": ["Do you want to tell me more about it?", "What happened next?"],
        "acknowledge": ["Mm-hm, I'm here.", "Okay, take your time."],
        "listening": ["Sure, tell me."],
        "thread_ack": ["That adds to an already hard situation.", "So that's on top of everything else."],
        "thread_ask": ["How are you coping with all of it?", "Which part is on your mind most right now?"],
        "still": ["It makes sense that it hasn't gone away yet. What's making it hardest right now?"],
        "comfort": ["You've been carrying a lot, and it's okay that it still hurts.", "It's clear this matters to you, and it's okay to take it slowly."],
        "offer": ["Is there anything that usually helps you a little when you feel like this?"],
    },
    "urdu": {
        "tentative_reflect": ["یہ آسان نہیں لگتا۔", "لگتا ہے اس میں کافی کچھ سنبھالنا پڑ رہا ہے۔", "یہ مشکل لگتا ہے۔"],
        "tentative_ask": ["یہ آپ کو کیسا لگ رہا ہے؟", "آپ کے لیے یہ کیسا رہا؟", "آپ اس بارے میں کیا سوچ رہے ہیں؟"],
        "answer_topic": ["یہ بھی میں ابھی جانچ نہیں سکتی: میں {topic} کے بارے میں معلومات تلاش نہیں کر سکتی۔ اگر آپ بتائیں کہ آپ کو کیا ملا ہے تو میں اسے سمجھنے میں مدد کر سکتی ہوں۔"],
        "reflect.happy": ["یہ سن کر بہت خوشی ہوئی۔", "اچھا لگا کہ آپ کے ساتھ ایسا ہوا۔"],
        "reflect.sad": ["افسوس ہے کہ آپ اس سے گزر رہے ہیں۔", "یہ واقعی تکلیف دہ لگتا ہے۔"],
        "reflect.angry": ["سمجھ آتا ہے کہ اس پر غصہ کیوں آیا۔", "اس سے کسی کا بھی صبر جواب دے جائے۔"],
        "reflect.fearful": ["اس بارے میں گھبراہٹ ہونا فطری ہے۔", "اتنی غیر یقینی میں انتظار کرنا مشکل ہوتا ہے۔"],
        "reflect.disgust": ["یہ واقعی بہت برا لگتا ہے۔", "کوئی تعجب نہیں کہ یہ آپ کو برا لگ رہا ہے۔"],
        "reflect.neutral": ["میں سمجھ رہی ہوں۔", "جی، سمجھ گئی۔"],
        "ask.happy": ["آپ کے لیے اس میں کیا خاص تھا؟", "آپ نے یہ خوشی کس کے ساتھ بانٹی؟"],
        "ask.sad": ["آپ خود کو کیسے سنبھال رہے ہیں؟", "ابھی کس چیز سے تھوڑی سی بھی مدد ملے گی؟"],
        "ask.angry": ["آپ چاہتے ہیں کہ اس کے بجائے کیا ہو؟", "اب تک آپ اسے کیسے سنبھال رہے ہیں؟"],
        "ask.fearful": ["تب تک کس چیز سے آپ کو تھوڑا سکون مل سکتا ہے؟", "انتظار میں سب سے مشکل کیا لگ رہا ہے؟"],
        "ask.disgust": ["آپ اس بارے میں کیا کرنا چاہیں گے؟", "کیا پہلے بھی ایسا ہوا ہے؟"],
        "ask.neutral": ["کیا آپ اس بارے میں کچھ اور بتانا چاہیں گے؟", "پھر کیا ہوا؟"],
        "acknowledge": ["جی، میں یہیں ہوں۔", "اچھا، آرام سے بتائیں۔"],
        "listening": ["جی، بتائیں۔"],
        "thread_ack": ["یہ پہلے سے مشکل صورتحال کو اور مشکل بنا دیتا ہے۔", "تو یہ باقی سب کے علاوہ ہے۔"],
        "thread_ask": ["آپ یہ سب کیسے سنبھال رہے ہیں؟", "ابھی سب سے زیادہ کون سی بات ذہن میں ہے؟"],
        "still": ["سمجھ آتا ہے کہ یہ ابھی ختم نہیں ہوا۔ ابھی سب سے زیادہ کیا چیز مشکل بنا رہی ہے؟"],
        "comfort": ["آپ بہت کچھ اٹھا رہے ہیں، اور ابھی تک تکلیف ہونا ٹھیک ہے۔", "صاف لگتا ہے کہ یہ آپ کے لیے اہم ہے، اور آہستہ آہستہ چلنا بھی ٹھیک ہے۔"],
        "offer": ["جب آپ ایسا محسوس کرتے ہیں تو عام طور پر کس چیز سے تھوڑی مدد ملتی ہے؟"],
    },
    "roman_urdu": {
        "tentative_reflect": ["Yeh aasaan nahi lagta.", "Lagta hai is mein kaafi kuch sambhalna par raha hai.", "Yeh mushkil lagta hai."],
        "tentative_ask": ["Yeh aap ko kaisa lag raha hai?", "Aap ke liye yeh kaisa raha?", "Aap is baare mein kya soch rahe hain?"],
        "answer_topic": ["Yeh bhi main abhi check nahi kar sakti: main {topic} ke baare mein maloomat talash nahi kar sakti. Agar aap batayein ke aap ko kya mila hai to main ise samajhne mein madad kar sakti hoon."],
        "reflect.happy": ["Yeh sun kar bohat khushi hui.", "Acha laga ke aap ke saath aisa hua."],
        "reflect.sad": ["Afsos hai ke aap is se guzar rahe hain.", "Yeh waqai takleef-deh lagta hai."],
        "reflect.angry": ["Samajh aata hai ke is par ghussa kyun aaya.", "Is se kisi ka bhi sabr jawab de jaye."],
        "reflect.fearful": ["Is baare mein ghabrahat hona fitri hai.", "Itni ghair-yaqeeni mein intezar karna mushkil hota hai."],
        "reflect.disgust": ["Yeh waqai bohat bura lagta hai.", "Koi ta'ajjub nahi ke yeh aap ko bura lag raha hai."],
        "reflect.neutral": ["Main samajh rahi hoon.", "Ji, samajh gayi."],
        "ask.happy": ["Aap ke liye is mein kya khaas tha?", "Aap ne yeh khushi kis ke saath baanti?"],
        "ask.sad": ["Aap khud ko kaise sambhal rahe hain?", "Abhi kis cheez se thori si bhi madad milegi?"],
        "ask.angry": ["Aap chahte hain ke is ke bajaye kya ho?", "Ab tak aap ise kaise sambhal rahe hain?"],
        "ask.fearful": ["Tab tak kis cheez se aap ko thora sukoon mil sakta hai?", "Intezar mein sab se mushkil kya lag raha hai?"],
        "ask.disgust": ["Aap is baare mein kya karna chahenge?", "Kya pehle bhi aisa hua hai?"],
        "ask.neutral": ["Kya aap is baare mein kuch aur batana chahenge?", "Phir kya hua?"],
        "acknowledge": ["Ji, main yahin hoon.", "Acha, aaram se batayein."],
        "listening": ["Ji, batayein."],
        "thread_ack": ["Yeh pehle se mushkil surat-e-haal ko aur mushkil bana deta hai.", "To yeh baaqi sab ke ilawa hai."],
        "thread_ask": ["Aap yeh sab kaise sambhal rahe hain?", "Abhi sab se zyada kaun si baat zehan mein hai?"],
        "still": ["Samajh aata hai ke yeh abhi khatam nahi hua. Abhi sab se zyada kya cheez mushkil bana rahi hai?"],
        "comfort": ["Aap bohat kuch utha rahe hain, aur abhi tak takleef hona theek hai.", "Saaf lagta hai ke yeh aap ke liye ahem hai, aur aahista aahista chalna bhi theek hai."],
        "offer": ["Jab aap aisa mehsoos karte hain to aam tor par kis cheez se thori madad milti hai?"],
    },
    "code_switched_roman": {
        "tentative_reflect": ["Yeh easy nahi lagta.", "Lagta hai is mein kaafi kuch handle karna par raha hai.", "Yeh tough lagta hai."],
        "tentative_ask": ["Yeh aap ko kaisa lag raha hai?", "Aap ke liye yeh kaisa raha?", "Aap is baare mein kya soch rahe hain?"],
        "answer_topic": ["Yeh bhi main abhi check nahi kar sakti: {topic} ke baare mein info look up nahi ho sakti. Aap ko jo mila hai woh share karein, main samajhne mein help kar sakti hoon."],
        "reflect.happy": ["Yeh sun kar bohat khushi hui, that's great.", "Acha laga ke aap ke saath yeh hua."],
        "reflect.sad": ["Sorry ke aap is se guzar rahe hain.", "Yeh really painful lagta hai."],
        "reflect.angry": ["Samajh aata hai ke is par ghussa kyun aaya.", "Is se kisi ka bhi patience khatam ho jaye."],
        "reflect.fearful": ["Is baare mein anxious hona normal hai.", "Itni uncertainty mein wait karna mushkil hota hai."],
        "reflect.disgust": ["Yeh really bura lagta hai.", "No wonder yeh aap ko bother kar raha hai."],
        "reflect.neutral": ["I hear you.", "Ji, samajh gayi."],
        "ask.happy": ["Aap ke liye is mein kya special tha?", "Aap ne yeh kis ke saath share kiya?"],
        "ask.sad": ["Aap khud ko kaise handle kar rahe hain?", "Abhi kis cheez se thori si help milegi?"],
        "ask.angry": ["Aap chahte hain ke instead kya ho?", "Ab tak aap ise kaise handle kar rahe hain?"],
        "ask.fearful": ["Tab tak kis cheez se thora calm feel ho sakta hai?", "Wait mein sab se hard kya lag raha hai?"],
        "ask.disgust": ["Aap is baare mein kya karna chahenge?", "Kya pehle bhi aisa hua hai?"],
        "ask.neutral": ["Kya aap is baare mein thora aur share karna chahenge?", "Phir kya hua?"],
        "acknowledge": ["Ji, main yahin hoon.", "Okay, aaram se batayein."],
        "listening": ["Sure, batayein."],
        "thread_ack": ["Yeh already mushkil situation ko aur hard bana deta hai.", "To yeh baaqi sab ke upar hai."],
        "thread_ask": ["Aap yeh sab kaise handle kar rahe hain?", "Abhi sab se zyada kaun si baat mind mein hai?"],
        "still": ["Makes sense ke yeh abhi khatam nahi hua. Abhi sab se zyada kya cheez hard bana rahi hai?"],
        "comfort": ["Aap bohat kuch carry kar rahe hain, aur abhi tak hurt hona okay hai.", "Clear hai ke yeh aap ke liye important hai, aur slowly chalna bhi okay hai."],
        "offer": ["Jab aap aisa feel karte hain to usually kis cheez se thori help milti hai?"],
    },
    "code_switched": {
        "tentative_reflect": ["یہ easy نہیں لگتا۔", "لگتا ہے اس میں کافی کچھ handle کرنا پڑ رہا ہے۔", "یہ tough لگتا ہے۔"],
        "tentative_ask": ["یہ آپ کو کیسا لگ رہا ہے؟", "آپ کے لیے یہ کیسا رہا؟", "آپ اس بارے میں کیا سوچ رہے ہیں؟"],
        "answer_topic": ["یہ بھی میں ابھی check نہیں کر سکتی: {topic} کے بارے میں info look up نہیں ہو سکتی۔ آپ کو جو ملا ہے وہ share کریں، میں سمجھنے میں help کر سکتی ہوں۔"],
        "reflect.happy": ["یہ سن کر بہت خوشی ہوئی، that's great۔", "اچھا لگا کہ آپ کے ساتھ یہ ہوا۔"],
        "reflect.sad": ["Sorry کہ آپ اس سے گزر رہے ہیں۔", "یہ really painful لگتا ہے۔"],
        "reflect.angry": ["سمجھ آتا ہے کہ اس پر غصہ کیوں آیا۔", "اس سے کسی کا بھی patience ختم ہو جائے۔"],
        "reflect.fearful": ["اس بارے میں anxious ہونا normal ہے۔", "اتنی uncertainty میں wait کرنا مشکل ہوتا ہے۔"],
        "reflect.disgust": ["یہ really برا لگتا ہے۔", "No wonder یہ آپ کو bother کر رہا ہے۔"],
        "reflect.neutral": ["I hear you۔", "جی، سمجھ گئی۔"],
        "ask.happy": ["آپ کے لیے اس میں کیا special تھا؟", "آپ نے یہ کس کے ساتھ share کیا؟"],
        "ask.sad": ["آپ خود کو کیسے handle کر رہے ہیں؟", "ابھی کس چیز سے تھوڑی سی help ملے گی؟"],
        "ask.angry": ["آپ چاہتے ہیں کہ instead کیا ہو؟", "اب تک آپ اسے کیسے handle کر رہے ہیں؟"],
        "ask.fearful": ["تب تک کس چیز سے تھوڑا calm محسوس ہو سکتا ہے؟", "Wait میں سب سے hard کیا لگ رہا ہے؟"],
        "ask.disgust": ["آپ اس بارے میں کیا کرنا چاہیں گے؟", "کیا پہلے بھی ایسا ہوا ہے؟"],
        "ask.neutral": ["کیا آپ اس بارے میں تھوڑا اور share کرنا چاہیں گے؟", "پھر کیا ہوا؟"],
        "acknowledge": ["جی، میں یہیں ہوں۔", "Okay، آرام سے بتائیں۔"],
        "listening": ["Sure، بتائیں۔"],
        "thread_ack": ["یہ already مشکل situation کو اور hard بنا دیتا ہے۔", "تو یہ باقی سب کے اوپر ہے۔"],
        "thread_ask": ["آپ یہ سب کیسے handle کر رہے ہیں؟", "ابھی سب سے زیادہ کون سی بات mind میں ہے؟"],
        "still": ["Makes sense کہ یہ ابھی ختم نہیں ہوا۔ ابھی سب سے زیادہ کیا چیز hard بنا رہی ہے؟"],
        "comfort": ["آپ بہت کچھ carry کر رہے ہیں، اور ابھی تک hurt ہونا okay ہے۔", "Clear ہے کہ یہ آپ کے لیے important ہے، اور آہستہ چلنا بھی okay ہے۔"],
        "offer": ["جب آپ ایسا feel کرتے ہیں تو usually کس چیز سے تھوڑی help ملتی ہے؟"],
    },
}
for _language, _additions in MORE_WORDINGS.items():
    for _path, _options in _additions.items():
        *_parents, _leaf = _path.split(".")
        _node = PHRASES[_language]
        for _key in _parents:
            _node = _node[_key]
        _node[_leaf] = _node.get(_leaf, []) + _options

# Replies for the conversational intents in ml/conversation_intent.py: plain,
# friendly and proportionate. Most do not end with a question, and none assumes
# a problem the user did not mention.
INTENT_PHRASES = {
    "english": {
        "alone_company": ["Having the place to yourself can get pretty quiet. I'm here if you want some company.", "A quiet house all to yourself! If you feel like chatting, I'm around."],
        "correction_ack": ["Ah, got it, thanks for clearing that up. I shouldn't have assumed anything was wrong.",
                           "Oh okay, my mistake. Thanks for setting me straight.",
                           "Fair enough, I read too much into it. Thanks for explaining."],
        "acknowledge_brief": ["Ah, got it.", "Okay, fair enough."],
        "correction_followup": {
            "hungry": ["Hopefully the food gets there soon.", "I hope you get something to eat soon."],
            "tired": ["I hope you get some rest soon."],
            "sleep": ["I hope you get some good sleep."],
            "unwell": ["I hope you feel better soon."],
            "busy": ["Hope the work eases up soon."],
        },
        "state_other": {
            "unwell": ["Ah, nothing serious then. I hope they feel better soon."],
            "tired": ["Sounds like they need some rest."],
            "sleep": ["Sounds like they need some sleep."],
            "hungry": ["Hopefully they get something to eat soon."],
            "busy": ["Sounds like they've got a lot on."],
        },
        "casual_chat": ["Of course! We can just talk, you don't have to explain anything. How has your day been so far?",
                        "Sure, I'm happy to chat. What have you been up to today?",
                        "I'd like that. So, what's been the best part of your day so far?"],
        "boredom": ["Being stuck with nothing to do gets boring fast. We can chat for a bit, or I can suggest something to pass the time.",
                    "Boredom is the worst. Want to just chat, or should I throw out a few ideas to pass the time?",
                    "Boring days really drag. We can talk about anything you like, a movie, music, whatever you're into."],
        "good_news": {
            "family": ["That's great, I'm glad! Enjoy the time with them.", "Aw, that's lovely to hear. Enjoy the rest of the day!"],
            "study": ["Congratulations, that's brilliant news!", "That's great, well done!"],
            "work": ["Congratulations! That's really exciting news.", "That's great news, well done!"],
            "health": ["That's such a relief, I'm really glad to hear it."],
            "relationships": ["That's lovely news, I'm really happy for you!"],
            "default": ["That's great news, I'm really happy for you!", "Yay, that's wonderful to hear!"],
        },
        "state": {"hungry": ["Being hungry while you wait is no fun. I hope the food arrives soon.",
                             "Hunger makes waiting feel so much longer. Is there a snack around to tide you over?"]},
    },
    "urdu": {
        "alone_company": ["گھر پر اکیلے ہوں تو کافی خاموشی ہو جاتی ہے۔ دل چاہے تو مجھ سے باتیں کر لیں، میں یہیں ہوں۔"],
        "correction_ack": ["اچھا، سمجھ گئی، وضاحت کا شکریہ۔ مجھے کچھ غلط فرض نہیں کرنا چاہیے تھا۔",
                           "اوہ اچھا، میری غلطی، بتانے کا شکریہ۔"],
        "acknowledge_brief": ["اچھا، سمجھ گئی۔"],
        "correction_followup": {
            "hungry": ["امید ہے کھانا جلدی آ جائے گا۔"],
            "tired": ["امید ہے آپ کو جلد آرام ملے گا۔"],
            "sleep": ["امید ہے آپ کو اچھی نیند آئے گی۔"],
            "unwell": ["امید ہے آپ جلدی ٹھیک ہو جائیں گے۔"],
            "busy": ["امید ہے کام جلد ہلکا ہو جائے گا۔"],
        },
        "state_other": {
            "unwell": ["اچھا، پھر کوئی پریشانی والی بات نہیں۔ اللہ انہیں جلد صحت دے۔"],
            "tired": ["لگتا ہے انہیں آرام کی ضرورت ہے۔"],
            "sleep": ["لگتا ہے انہیں نیند کی ضرورت ہے۔"],
            "hungry": ["امید ہے انہیں جلدی کچھ کھانے کو مل جائے۔"],
            "busy": ["لگتا ہے ان پر کافی کام ہے۔"],
        },
        "casual_chat": ["ضرور! ہم بس باتیں کر سکتے ہیں، کچھ سمجھانے کی ضرورت نہیں۔ آج آپ کا دن کیسا گزر رہا ہے؟",
                        "بالکل، مجھے آپ سے بات کر کے اچھا لگے گا۔ آج کیا کیا کیا؟"],
        "boredom": ["کچھ کرنے کو نہ ہو تو واقعی بوریت ہو جاتی ہے۔ چاہیں تو ہم باتیں کر لیتے ہیں، یا میں وقت گزارنے کے لیے کچھ مشورے دے دوں؟",
                    "بوریت واقعی بری چیز ہے۔ کسی بھی چیز پر بات کر لیتے ہیں، فلم، گانے، جو آپ کو پسند ہو۔"],
        "good_news": {
            "family": ["یہ تو بہت اچھی بات ہے! سن کر بہت خوشی ہوئی۔"],
            "study": ["بہت بہت مبارک ہو! یہ واقعی زبردست خبر ہے۔"],
            "work": ["مبارک ہو! یہ بہت خوشی کی خبر ہے۔"],
            "health": ["یہ تو بڑے سکون کی بات ہے، سن کر بہت خوشی ہوئی۔"],
            "relationships": ["واہ، بہت مبارک ہو! یہ تو بڑی خوشی کی بات ہے۔"],
            "default": ["واہ، یہ تو بہت اچھی خبر ہے! سن کر بہت خوشی ہوئی۔", "بہت مبارک ہو، یہ زبردست ہے!"],
        },
        "state": {"hungry": ["بھوک میں انتظار کرنا مشکل ہوتا ہے۔ امید ہے کھانا جلدی آ جائے گا۔"]},
    },
    "roman_urdu": {
        "alone_company": ["Ghar par akele hon to kaafi khamoshi ho jati hai. Dil chahe to mujh se baatein kar lein, main yahin hoon."],
        "correction_ack": ["Acha, samajh gayi, wazahat ka shukriya. Mujhe kuch ghalat farz nahi karna chahiye tha.",
                           "Oh acha, meri ghalti, batane ka shukriya."],
        "acknowledge_brief": ["Acha, samajh gayi."],
        "correction_followup": {
            "hungry": ["Umeed hai khana jaldi aa jayega."],
            "tired": ["Umeed hai aap ko jaldi aaram mil jayega."],
            "sleep": ["Umeed hai aap ko achi neend aayegi."],
            "unwell": ["Umeed hai aap jaldi theek ho jayenge."],
            "busy": ["Umeed hai kaam jaldi halka ho jayega."],
        },
        "state_other": {
            "unwell": ["Acha, phir koi pareshani wali baat nahi. Allah unhein jaldi sehat de."],
            "tired": ["Lagta hai unhein aaram ki zaroorat hai."],
            "sleep": ["Lagta hai unhein neend ki zaroorat hai."],
            "hungry": ["Umeed hai unhein jaldi kuch khane ko mil jaye."],
            "busy": ["Lagta hai un par kaafi kaam hai."],
        },
        "casual_chat": ["Zaroor! Hum bas baatein kar sakte hain, kuch samjhane ki zaroorat nahi. Aaj aap ka din kaisa guzar raha hai?",
                        "Bilkul, mujhe aap se baat kar ke acha lagega. Aaj kya kya kiya?"],
        "boredom": ["Kuch karne ko na ho to waqai boriyat ho jati hai. Chahein to hum baatein kar lete hain, ya main time pass ke liye kuch ideas de doon?",
                    "Boriyat waqai buri cheez hai. Kisi bhi cheez par baat kar lete hain, film, gaane, jo aap ko pasand ho."],
        "good_news": {
            "family": ["Yeh to bohat achi baat hai! Sun kar bohat khushi hui."],
            "study": ["Bohat bohat mubarak ho! Yeh waqai zabardast khabar hai."],
            "work": ["Mubarak ho! Yeh bohat khushi ki khabar hai."],
            "health": ["Yeh to bare sukoon ki baat hai, sun kar bohat khushi hui."],
            "relationships": ["Wah, bohat mubarak ho! Yeh to bari khushi ki baat hai."],
            "default": ["Wah, yeh to bohat achi khabar hai! Sun kar bohat khushi hui.", "Bohat mubarak ho, yeh zabardast hai!"],
        },
        "state": {"hungry": ["Bhook mein intezar karna mushkil hota hai. Umeed hai khana jaldi aa jayega."]},
    },
    "code_switched_roman": {
        "alone_company": ["Ghar par akele hon to kaafi quiet ho jata hai. Agar chat karna ho to main yahin hoon."],
        "correction_ack": ["Oh okay, got it, clear karne ka shukriya. Mujhe kuch assume nahi karna chahiye tha.",
                           "Acha, my mistake, batane ka thanks."],
        "acknowledge_brief": ["Acha, got it."],
        "correction_followup": {
            "hungry": ["Hopefully khana jaldi aa jaye."],
            "tired": ["Hope aap ko jaldi rest mil jaye."],
            "sleep": ["Hope aap ko achi neend aaye."],
            "unwell": ["Hope aap jaldi theek ho jayein."],
            "busy": ["Hope kaam jaldi halka ho jaye."],
        },
        "state_other": {
            "unwell": ["Acha, phir koi tension wali baat nahi. Hope woh jaldi theek ho jayein."],
            "tired": ["Lagta hai unhein rest ki zaroorat hai."],
            "sleep": ["Lagta hai unhein neend ki zaroorat hai."],
            "hungry": ["Hope unhein jaldi kuch khane ko mil jaye."],
            "busy": ["Lagta hai un par kaafi kaam hai."],
        },
        "casual_chat": ["Of course! Hum bas baatein kar sakte hain, kuch explain karne ki zaroorat nahi. Aaj ka din kaisa ja raha hai?",
                        "Sure, mujhe aap se baat kar ke acha lagega. Aaj kya kya kiya?"],
        "boredom": ["Kuch karne ko na ho to boring ho jata hai. Chahein to hum chat kar lete hain, ya main time pass ke liye kuch ideas de doon?",
                    "Boredom is the worst. Kisi bhi cheez par baat kar lete hain, movies, music, jo aap ko pasand ho."],
        "good_news": {
            "family": ["That's great, sun kar bohat acha laga!"],
            "study": ["Congratulations! Yeh really zabardast news hai."],
            "work": ["Congratulations! Bohat exciting news hai."],
            "health": ["Yeh to bohat relief ki baat hai, sun kar khushi hui."],
            "relationships": ["Wow, bohat mubarak ho! That's lovely."],
            "default": ["Wow, yeh to great news hai! Sun kar bohat khushi hui.", "Congratulations, yeh zabardast hai!"],
        },
        "state": {"hungry": ["Bhook mein wait karna mushkil hota hai. Hope khana jaldi aa jaye."]},
    },
    "code_switched": {
        "alone_company": ["گھر پر اکیلے ہوں تو کافی quiet ہو جاتا ہے۔ اگر chat کرنا ہو تو میں یہیں ہوں۔"],
        "correction_ack": ["اچھا، got it، وضاحت کا شکریہ۔ مجھے کچھ assume نہیں کرنا چاہیے تھا۔",
                           "اوہ okay، my mistake، بتانے کا شکریہ۔"],
        "acknowledge_brief": ["اچھا، got it۔"],
        "correction_followup": {
            "hungry": ["امید ہے کھانا جلدی آ جائے گا۔"],
            "tired": ["امید ہے آپ کو جلدی rest ملے گا۔"],
            "sleep": ["امید ہے اچھی نیند آئے گی۔"],
            "unwell": ["Hope آپ جلدی ٹھیک ہو جائیں۔"],
            "busy": ["امید ہے کام جلدی ہلکا ہو جائے گا۔"],
        },
        "state_other": {
            "unwell": ["اچھا، پھر کوئی tension والی بات نہیں۔ Hope وہ جلدی ٹھیک ہو جائیں۔"],
            "tired": ["لگتا ہے انہیں rest کی ضرورت ہے۔"],
            "sleep": ["لگتا ہے انہیں نیند کی ضرورت ہے۔"],
            "hungry": ["Hope انہیں جلدی کچھ کھانے کو مل جائے۔"],
            "busy": ["لگتا ہے ان پر کافی کام ہے۔"],
        },
        "casual_chat": ["Of course! ہم بس باتیں کر سکتے ہیں، کچھ explain کرنے کی ضرورت نہیں۔ آج کا دن کیسا جا رہا ہے؟",
                        "Sure، مجھے آپ سے بات کر کے اچھا لگے گا۔ آج کیا کیا کیا؟"],
        "boredom": ["کچھ کرنے کو نہ ہو تو boring ہو جاتا ہے۔ چاہیں تو ہم chat کر لیتے ہیں، یا میں کچھ ideas دے دوں؟",
                    "Boredom is the worst۔ کسی بھی چیز پر بات کر لیتے ہیں، movies، music، جو آپ کو پسند ہو۔"],
        "good_news": {
            "family": ["That's great، سن کر بہت اچھا لگا!"],
            "study": ["Congratulations! یہ واقعی زبردست news ہے۔"],
            "work": ["Congratulations! بہت exciting news ہے۔"],
            "health": ["یہ تو بہت relief کی بات ہے، سن کر خوشی ہوئی۔"],
            "relationships": ["Wow، بہت مبارک ہو! That's lovely۔"],
            "default": ["Wow، یہ تو great news ہے! سن کر بہت خوشی ہوئی۔", "Congratulations، یہ زبردست ہے!"],
        },
        "state": {"hungry": ["بھوک میں wait کرنا مشکل ہوتا ہے۔ Hope کھانا جلدی آ جائے۔"]},
    },
}


def _merge_intent_phrases(target: dict, additions: dict) -> None:
    """Add the intent banks. A list for an existing slot (e.g. state.hungry)
    goes first, so the more specific wording is preferred."""
    for key, value in additions.items():
        if isinstance(value, dict):
            _merge_intent_phrases(target.setdefault(key, {}), value)
        else:
            target[key] = value + [option for option in target.get(key, []) if option not in value]


for _language, _additions in INTENT_PHRASES.items():
    _merge_intent_phrases(PHRASES[_language], _additions)
for _language, _additions in SMALL_TALK_PHRASES.items():
    _merge_intent_phrases(PHRASES[_language], _additions)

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
              "imtehan", "parhai", "padhai", "scholarship", "امتحان", "نتیجہ", "رزلٹ", "پڑھائی",
              "کلاس", "یونیورسٹی", "اسکول", "پرچہ"},
    "work": {"job", "office", "boss", "work", "interview", "promotion", "salary", "naukri",
             "nokri", "daftar", "نوکری", "دفتر", "تنخواہ", "انٹرویو"},
}

CRISIS_PATTERNS = [
    r"\bsuicid\w*", r"\bkill(ing)? myself\b", r"\bend(ing)? my (own )?life\b", r"\bwant(ed)? to die\b", r"\bwanna die\b",
    r"\bdon'?t (want to|wanna) (live|be alive|exist)\b", r"\bself[- ]?harm\w*", r"\bhurt(ing)? myself\b",
    r"\bno reason to (live|be alive)\b", r"\btak(e|ing) my (own )?life\b", r"\bend it all\b",
    r"\bbetter off (dead|without me)\b", r"\bwish i (was|were) (dead|never born)\b", r"\bcutting myself\b",
    r"\bhang(ing)? myself\b", r"\btired of (living|being alive)\b", r"\b(life is(n'?t| not)|not) worth living\b",
    r"\bno point (in )?living\b", r"\bnever wake up\b", r"\b(don'?t|do not) want to wake up (again|anymore|any more|ever)\b",
    r"\bcan'?t live (anymore|any more)\b",
    r"\bkhud ?kushi\b", r"\bmar(na)? (jana )?chah(ta|ti)\b", r"\bmarne ka (dil|mann|man|jee)\b",
    r"\bjeena nahi(n)? chah(ta|ti)\b", r"\bjeene ka (dil|mann|man|jee) nahi", r"\bzindagi khatam\b",
    r"\bapni jaan (le|lena|lelun|lelu|de)\b", r"\bkhud ko (khatam|maar|nuqsan|nuksan)\b", r"\bkash main? mar ja",
    r"\bjeene (ki|ka) (koi )?(wajah|faida|faeda|maqsad) nahi",
    "خودکشی", "خود کشی", "مرنا چاہتا", "مرنا چاہتی", "مر جانا چاہت", "جینا نہیں چاہتا", "جینا نہیں چاہتی",
    "زندگی ختم کر", "مرنے کا دل", "جینے کا دل نہیں", "اپنی جان لے", "خود کو ختم", "خود کو نقصان", "کاش میں مر جا",
    "جینے کی کوئی وجہ نہیں",
]
# Despair without a stated wish to die ("I can't go on anymore"). Most often it
# means exhaustion, so ECHON comforts first and then asks gently which it is. An
# emergency number at this point would only shut the person down.
DESPAIR_PATTERNS = [
    r"\bcan(?:'?t| ?not) (?:go on|keep going)(?=\W*$|[.,!?;]| (?:anymore|any more|any longer|like this|living|but|and|i|with (?:this|my) life)\b)",
    r"\bcan(?:'?t| ?not) live like this\b", r"\bnothing matters (?:to me )?(?:anymore|any more)\b",
    r"\bwhat(?:'?s| is) the point (?:of|in) (?:anything|everything|living|life|going on|it all|trying anymore)\b",
    r"\b(?:given|giving|give|gave) up on (?:life|everything|myself)\b", r"\b(?:so |just |really )?tired of (?:everything|it all|life)\b",
    r"\b(?:no|lost all|don'?t have any) hope(?: left)?(?=\W*$|[.,!?;]| (?:anymore|for me|in life)\b)",
    r"\b(?:don'?t see|there(?:'?s| is) no|no) way out(?=\W*$|[.,!?;]| (?:of this|for me)\b)",
    r"^\W*(?:(?:i|honestly|just|really|so|ab|yaar|bas)\W+){0,3}can(?:'?t| ?not) (?:take|do) (?:it|this) (?:anymore|any more|any longer)\W*$",
    r"^\W*(?:(?:yaar|bas|main)\W+)*(?:(?:mujh ?se )?ab (?:aur )?(?:barda+sht )?|(?:mujh ?se )?(?:aur )?barda+sht )"
    r"nahi+n? hot[ai](?: (?:ab|mujh ?se|yaar))*\W*$",
    r"\bhimm?at (?:khatam|toot|nahi+n? rahi|jawab de)", r"\b(?:sab|sab kuch|zindagi|life) se (?:thak|tang)\b",
    r"\bkoi (?:umeed|umm?eed) (?:nahi+n?|baqi nahi+n?)\b",
    r"^\W*(?:(?:یار|بس|میں)\W+)*(?:(?:مجھ سے )?اب (?:اور )?(?:برداشت )?|(?:مجھ سے )?(?:اور )?برداشت )نہیں ہوت[اای](?: (?:اب|مجھ سے|یار))*\W*$",
    "ہمت نہیں رہی", "ہمت ختم", "ہمت ٹوٹ", "زندگی سے تنگ", "زندگی سے تھک", "سب سے تھک", "سب کچھ سے تھک", "کوئی امید نہیں", "امید نہیں رہی",
]
# Answers to "is everything too much, or have you had thoughts of ending your
# life?". An unclear yes is treated as the serious one.
WORN_OUT_ANSWER = re.compile(
    r"\b(no|nope|not (that|the second|suicidal|like that)|too much|just tired|tired|exhausted|worn out|overwhelm\w*|first( one)?|"
    r"nahi+n?|nai|thak\w*|thakan|had se zyada|pehl[ai]|zyada)\b|نہیں|تھک|حد سے زیادہ|پہلی", re.IGNORECASE)
THOUGHTS_ANSWER = re.compile(
    r"\b(both|dono|second( one)?|the latter|doosr[ai]|dusr[ai]|sometimes|kabhi ?kabhi|(those|have|had|having|get) (these |those )?thoughts|"
    r"khayal (aate|ata|aa rah\w+)|dying|yes|yeah|yep|haan?|han|ji|maybe|shayad|i don'?t know|idk|not sure|pata nahi+n?)\b"
    r"|دونوں|دوسری|کبھی کبھی|خیال آ|ہاں|جی|شاید|پتا نہیں|پتہ نہیں", re.IGNORECASE)
CLEAR_THOUGHTS = re.compile(r"\b(both|dono|second|latter|doosr[ai]|dusr[ai]|sometimes|kabhi ?kabhi|dying)\b|دونوں|دوسری|کبھی کبھی", re.IGNORECASE)
# Someone else is at risk: the person writing needs to know how to help.
CRISIS_OTHER = re.compile(
    r"\b(friend|brother|sister|mother|father|mom|mum|dad|cousin|roommate|classmate|he|she|they|dost|bhai|behen|behan)\b"
    r"[^.!?]{0,60}\b(suicid\w*|kill (him|her|them)sel(f|ves)|wants? to die|end (his|her|their) life|khud ?kushi|"
    r"hurt(ing)? (him|her|them)sel(f|ves))"
    r"|(دوست|بھائی|بہن|امی|ابو)[^۔!؟]{0,60}(خودکشی|خود کشی|مرنا چاہت)", re.IGNORECASE)
FIRST_PERSON_RISK = re.compile(r"\b(myself|my (own )?life|i('m| am)? (also |too )?(want|wanna|suicidal|feel suicidal))\b", re.IGNORECASE)
# Short answers to "Are you safe?" on the turn after a crisis reply.
UNSAFE_ANSWER = re.compile(
    r"^\W*(no+|nope|not really|not safe|i'?m not( safe)?|i am not( safe)?|i don'?t know|idk|not sure|maybe|nahi+n?|nai|"
    r"pata nahi+n?|shayad|نہیں|نہی|پتا نہیں|پتہ نہیں|معلوم نہیں|شاید)\b", re.IGNORECASE)
SAFE_ANSWER = re.compile(
    r"^\W*(yes|yeah|yep|yup|i'?m (safe|okay|ok|fine)|i am (safe|okay|ok|fine)|safe|haan?|han|ji|jee|theek|mehfooz|"
    r"ہاں|جی|محفوظ|ٹھیک)\b", re.IGNORECASE)

# The advice-request phrases are shared with ml/dialogue.py.
ADVICE_PATTERNS = SHARED_ADVICE_PATTERNS
FIRST_PERSON = re.compile(r"\b(?:i|my|me|mujhe|mera|meri|mere|main|agar)\b|مجھے|میرا|میری|میں|اگر", re.IGNORECASE)
QUESTION_RE = re.compile(
    r"\?|؟|^\s*(?:what|why|how|when|where|who|which|can|could|is|are|do|does|kya|kyun|kaise|kab|kahan|kaun)\b",
    re.IGNORECASE)

# Signs of deciding what to work on. Topic nouns such as "laptop" or
# "machine learning" are deliberately not here: on their own they say nothing
# about planning ("my ML report is going well").
PLANNING_WORDS = {"plan my", "planning my", "deciding between", "choosing between", "can't decide",
                  "cannot decide", "thinking whether", "سوچ رہی", "سوچ رہا", "کام کرو"}


def _matches(patterns, text):
    lowered = text.lower()
    return any(re.search(pattern, lowered) for pattern in patterns)


def detect_crisis(text: str) -> bool:
    text = (text or "").replace("\u2019", "'")  # phones type curly apostrophes
    return _matches(CRISIS_PATTERNS, normalize_urdu(text)) or crisis_about_someone_else(text)


def detect_despair(text: str) -> bool:
    return _matches(DESPAIR_PATTERNS, normalize_urdu((text or "").replace("\u2019", "'")))


def answers_despair_question(text: str, history: list[dict] | None) -> str | None:
    """"thoughts" or "worn_out" when a short message answers the question asked
    after "I can't go on"; None for anything else."""
    if not history or history[-1].get("strategy") != "crisis_comfort" or len((text or "").split()) > 14:
        return None
    text = text.replace("\u2019", "'")
    if CLEAR_THOUGHTS.search(text):
        return "thoughts"
    if WORN_OUT_ANSWER.search(text) and not re.search(r"\bpata nahi|پتا نہیں|پتہ نہیں", text, re.IGNORECASE):
        return "worn_out"
    return "thoughts" if THOUGHTS_ANSWER.search(text) else None


def crisis_about_someone_else(text: str) -> bool:
    text = (text or "").replace("\u2019", "'")
    return bool(CRISIS_OTHER.search(text)) and not FIRST_PERSON_RISK.search(text)


def recent_crisis(history: list[dict] | None, turns: int = 4) -> bool:
    """Whether one of the last few replies was a safety reply. Those chats stay
    gentle: no jokes, no cheerfulness, no quick change of subject."""
    return any(str(turn.get("strategy")).startswith("crisis") for turn in (history or [])[-turns:])


def answers_safety_question(text: str, history: list[dict] | None) -> str | None:
    """"unsafe" or "safe" when a short message answers the previous reply's
    "Are you safe?"; None for anything else."""
    if not history or history[-1].get("strategy") != "crisis" or len((text or "").split()) > 8:
        return None
    text = text.replace("\u2019", "'")
    return "unsafe" if UNSAFE_ANSWER.match(text) else "safe" if SAFE_ANSWER.match(text) else None


def detect_response_intent(text: str) -> str:
    """Return "advice", "question", "planning", or "general" (whole-word matches).

    A request for help is "advice"; any other question is "question", so a
    question that happens to mention a planning keyword ("machine learning",
    "laptop") is answered rather than given a deadline-planning reply.
    """
    if _matches(ADVICE_PATTERNS, normalize_urdu(text)):
        return "advice"
    # normalize_urdu() replaces "؟" with a space, so check the raw text too.
    if QUESTION_RE.search(normalize_urdu(text)) or QUESTION_RE.search(text or ""):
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


STATE_ORDER = ("unwell", "sleep", "tired", "hungry", "busy")
WHAT_HAPPENED = re.compile(r"what happened|what has been|کیا ہوا|kya hua|ke kya hua|کہ کیا ہوا", re.IGNORECASE)
# Strategies that answer a conversational move; they never fall back to a
# reflect-and-ask template, because a question there would be unnecessary.
CONVERSATIONAL_STRATEGIES = {"acknowledge_agreement", "acknowledge", "acknowledge_thanks",
                             "respond_disagreement", "physical_state", "support_plan",
                             "accept_correction", "casual_chat", "boredom", "share_joy", "keep_company",
                             "casual_engage", "joke", "medical_urgent", "clarify_transcript"}
# Intents whose words describe a situation or a request, not distress: a
# negative model reading on them is not reflected back (see planned_emotion).
SITUATIONAL_INTENTS = {"physical_need", "boredom", "companionship", "correction", "alone"}
# Which topic form (ml.dialogue_state.extract_topic) each reply language uses,
# and the plain phrase used when there is no topic in that form.
TOPIC_SCRIPT = {"english": "en", "roman_urdu": "roman", "code_switched_roman": "roman",
                "urdu": "urdu", "code_switched": "urdu"}
TOPIC_FALLBACK = {"advice_topic": ("advice",), "answer_topic": ("answer_question",),
                  "arrival_item": ("arrival_plain",), "waiting_item": ("waiting_plain",),
                  "clarified": ("clarified", "plain")}
# Greetings, small talk, questions about ECHON, leave-taking, and "what do you
# mean?" about ECHON's previous reply. Like the strategies above, they never
# fall back to a reflect-and-ask template.
SOCIAL_STRATEGIES = {"greeting", "small_talk", "about_echon", "closing", "explain_previous"}
EXPLAIN_FAMILY = {"advice": "advice", "planning": "advice", "comfort_offer": "advice",
                  "answer_question": "lookup"}


def _social_plan(dialogue: dict | None, history: list[dict] | None) -> tuple[str, list[tuple]] | None:
    """Replies to greetings, "how are you", questions about ECHON itself,
    leave-taking, and "what do you mean?" (ml.dialogue.social_moves)."""
    moves = (dialogue or {}).get("social") or []
    if not moves:
        return None
    if "meta_clarification" in moves and history:
        family = EXPLAIN_FAMILY.get(history[-1].get("strategy") or "", "default")
        return "explain_previous", [("explain", family)]
    about = next((move.split(":", 1)[1] for move in moves if move.startswith("about_echon:")), None)
    if about:
        return "about_echon", [("about", about)]
    if "closing" in moves:
        return "closing", [("closing",)]
    greeting = "salam" if "salam" in moves else "greeting" if "greeting" in moves else None
    if "how_are_you" in moves:
        return "small_talk", ([("greet", greeting)] if greeting else []) + [("how_are_you",)]
    if greeting:
        return "greeting", [("greet", greeting), ("greet_ask",)]
    return None


def _conversational_plan(dialogue: dict | None, emotion: str | None,
                         text_uncertain: bool) -> tuple[str, list[tuple]] | None:
    """Replies to agreement, acknowledgment, thanks, disagreement, and plain
    physical-state statements. Returns None when the message is something else
    or carries a clear negative emotion that deserves its own reply."""
    if not dialogue:
        return None
    act = dialogue.get("act")
    clear_negative = emotion in NEGATIVE_EMOTIONS and not text_uncertain
    if clear_negative and act != "disagreement":
        return None
    if act == "agreement":
        return "acknowledge_agreement", [("agree_ack",)]
    if act == "thanks":
        return "acknowledge_thanks", [("thanks_reply",)]
    if act == "acknowledgment":
        if dialogue.get("previous_question"):
            # "yes" / "haan" to an open question means "go on", not a decision.
            return "acknowledge", [("listening",)]
        return "acknowledge", [("acknowledge",)]
    if act == "disagreement":
        return "respond_disagreement", [("disagree_ack",)]
    states = [s for s in STATE_ORDER if s in (dialogue.get("physical_states") or [])]
    if states and act in {"information", "emotional_disclosure"} and emotion in {None, "neutral"}:
        # "I'm tired" is a state, not sadness: acknowledge it without advice.
        return "physical_state", [("state", states[0])]
    return None


def planned_emotion(emotion: str | None, emotion_support: str | None,
                    intent: dict | None = None) -> str | None:
    """The emotion the reply acts on. An unconfirmed positive reading (e.g.
    "lots of work today" read as admiration) and any contradicted reading
    (the words point the other way) are treated as neutral; an unconfirmed
    negative one keeps its direction (plan_response softens how it is
    reflected). A negative reading on a message whose words describe a
    situation (hungry, bored, alone, asking to chat, correcting ECHON) without
    any words of distress is treated as neutral, so ECHON does not answer
    boredom as sadness. Good news with no negative reading counts as happy.
    The model's own reading is reported unchanged elsewhere."""
    intent = intent or {}
    if emotion_support == "contradicted" and emotion not in {None, "neutral"}:
        return "neutral"
    if emotion_support == "unconfirmed" and emotion in POSITIVE_EMOTIONS:
        return "neutral"
    if emotion in NEGATIVE_EMOTIONS and intent.get("intent") in SITUATIONAL_INTENTS and not intent.get("distress"):
        return "neutral"
    if intent.get("intent") == "good_news" and emotion not in NEGATIVE_EMOTIONS:
        return "happy"
    return emotion


def _intent_plan(intent: dict, dialogue: dict | None, history: list[dict] | None,
                 text: str) -> tuple[str, list[tuple]] | None:
    """Replies chosen by what the user wants from the turn
    (ml/conversation_intent.py). Returns None for intents the general planner
    handles (advice, questions, distress, continuations, ordinary statements)."""
    name = intent.get("intent")
    states = [s for s in STATE_ORDER if s in ((dialogue or {}).get("physical_states") or [])]
    if name == "correction" and history and "clarification" not in intent.get("signals", []):
        if states and intent.get("state_subject") == "other":
            return "accept_correction", [("state_other", states[0])]
        parts = [("correction_ack",)]
        # Keep hold of what the user did say earlier ("I'm hungry"): the
        # correction removes the wrong assumption, not the actual situation.
        earlier = [s for turn in reversed(history[-3:]) for s in physical_states(turn.get("text") or "")]
        known = states or [s for s in STATE_ORDER if s in earlier]
        if known:
            parts.append(("correction_followup", known[0]))
        return "accept_correction", parts
    if name == "companionship":
        return "casual_chat", [("casual_chat",)]
    if name == "boredom":
        opening = [("acknowledge_brief",)] if intent.get("corrects_previous") else []
        return "boredom", opening + [("boredom",)]
    if name == "joke":
        return "joke", [("joke",)]
    if name in {"casual", "good_news", "continuation"}:
        # "it's here finally!" after "I ordered biryani": use the user's own detail.
        awaited = awaited_item(text, history)
        if awaited:
            _, item = awaited
            return "share_joy", [("arrival_item", {"topic": item})] if item else [("arrival_plain",)]
    if name == "good_news":
        activity = detect_activity(text)
        if activity and activity != "chill" and not has_good_event(text) and not STATED_JOY.search(text):
            # Enjoying a film, a meal or a game ("movie dekhi, maza aa gaya")
            # gets a friendly comment, not "that's great news!".
            return "casual_engage", [("casual_followup", activity)
                                     if activity in {"movie", "food", "game"} else ("casual", activity)]
        return "share_joy", [("good_news", detect_topic(text) or "default")]
    if name == "alone":
        return "keep_company", [("alone_company",)]
    symptom = detect_symptom(text) if name == "physical_need" else None
    if symptom and intent.get("state_subject") != "other":
        return "physical_state", [("symptom", symptom)]
    if name == "physical_need" and states:
        if intent.get("state_subject") == "other":
            return "physical_state", [("state_other", states[0])]
        return "physical_state", [("state", states[0])]
    return None


# The user says they are happy (not just that something was fun): share it.
STATED_JOY = re.compile(r"\b(?:so |really |very )?(?:happy|excited|thrilled|overjoyed|yay|khush|bohat khushi)\b"
                        r"|خوش|خوشی", re.IGNORECASE)


def _casual_engage(text, response_intent, intent_detail, emotion, history, dialogue):
    """Join in ordinary small talk ("I watched Inception last night") instead
    of asking how the user feels about it. Only for casual statements with no
    distress, no negative reading, no open sad thread, and no question/advice."""
    if intent_detail.get("intent") not in {"casual", "continuation"} or intent_detail.get("distress"):
        return None
    if response_intent != "general" or (dialogue or {}).get("act") in {"question", "advice_request", "clarification"}:
        return None
    if emotion in NEGATIVE_EMOTIONS or thread_is_negative(history or []):
        return None
    waiting = waiting_for(text)
    if waiting:
        # "I ordered biryani, waiting for it": it has not arrived yet.
        _, item = waiting
        return "casual_engage", [("waiting_item", {"topic": item})] if item else [("waiting_plain",)]
    activity = detect_activity(text)
    if activity:
        return "casual_engage", [("casual", activity)]
    earlier = previous_user_activity(history)
    if earlier and (is_laughing(text) or intent_detail.get("intent") == "continuation"):
        key = earlier if earlier in PHRASES["english"]["casual_followup"] else "generic"
        return "casual_engage", [("casual_followup", key)]
    if is_laughing(text):
        return "casual_engage", [("casual_followup", "generic")]
    return None


def plan_response(
    text: str,
    emotion: str | None,
    history: list[dict] | None = None,
    interpretation: dict | None = None,
    fused_emotions: dict | None = None,
    dialogue: dict | None = None,
    text_uncertain: bool = False,
    emotion_support: str | None = None,
    transcript_uncertain: bool = False,
) -> tuple[str, list[tuple]]:
    """Choose a strategy and the phrase slots that realize it.

    `interpretation` is the output of ml.disagreement.interpret_disagreement.
    `dialogue` is the ml.dialogue reading of the message (conversational act,
    relation to the previous turn, physical states); without it the planner
    behaves as before.
    Returns (strategy, parts) where each part is a key path into PHRASES.
    `history` holds earlier turns, oldest first, as {"emotion", "response",
    "strategy"}.
    `emotion_support` is ml.text_emotion's evidence check for the emotion
    ("unconfirmed" when it rests only on evaluative labels the words do not
    back); see planned_emotion.
    """
    if not text.strip():
        return "empty", [("empty",)]
    if detect_crisis(text):
        return "crisis", [("crisis_other",) if crisis_about_someone_else(text) else ("crisis",)]
    safety = answers_safety_question(text, history)
    about_other = safety and crisis_about_someone_else(history[-1].get("text") or "")
    if safety == "unsafe":
        return "crisis", [("crisis_other_unsafe",) if about_other else ("crisis_unsafe",)]
    if safety == "safe" and not about_other:
        return "crisis_checkin", [("crisis_checkin",)]
    despair = answers_despair_question(text, history)
    if despair:
        return ("crisis", [("crisis",)]) if despair == "thoughts" else ("crisis_listen", [("crisis_listen",)])
    if detect_despair(text):
        # The question is asked once; after that ECHON simply stays and listens.
        return ("crisis_stay", [("crisis_stay",)]) if recent_crisis(history) else ("crisis_comfort", [("crisis_comfort",)])
    intent_detail = (dialogue or {}).get("intent_detail") or {}
    if intent_detail.get("medical_urgent"):
        return "medical_urgent", [("medical_urgent",)]
    if transcript_uncertain:
        # Misheard words must not be answered as if they were certain.
        return "clarify_transcript", [("clarify_transcript",)]
    social = _social_plan(dialogue, history)
    if social:
        return social
    intent_detail = (dialogue or {}).get("intent_detail") or {}
    routed = _intent_plan(intent_detail, dialogue, history, text)
    if routed:
        return routed
    distress = intent_detail.get("distress", True) if intent_detail else True
    state = track_state(text, history, dialogue)
    topic_slot = {"topic": state["topic"]}

    interpretation = interpretation or {}
    # When the voice reading is unreliable it must not steer the reply either,
    # even silently through the fused emotion: follow the words instead.
    if interpretation.get("text_emotion") and AUDIO_PROBLEMS & set(interpretation.get("reliability_reasons", [])):
        emotion = interpretation["text_emotion"]
    emotion = emotion if emotion in PHRASES["english"]["reflect"] else None
    # An unconfirmed negative reading keeps its direction but is reflected
    # gently ("That doesn't sound easy") and never triggers the rules that
    # assert a mood ("something has shifted", the comfort sequence).
    # A positive label the words contradict ("I'm so done with this" read as
    # pride) is answered the same gentle way, following the words.
    tentative = (emotion_support == "unconfirmed" and emotion in NEGATIVE_EMOTIONS) or \
        (emotion_support == "contradicted" and emotion in POSITIVE_EMOTIONS)
    emotion = planned_emotion(emotion, emotion_support, intent_detail)

    intent = detect_response_intent(text)
    if dialogue and intent in {"general", "planning"}:
        # The dialogue layer also recognises questions without "?" such as
        # "..., what you said." and Urdu-script advice requests.
        intent = {"advice_request": "advice", "question": "question"}.get(dialogue.get("act"), intent)
    if emotion == "sad" and names_own_sadness(text):
        # "What can I say about the reason for my sorrows?" is not a question
        # to look up, and they said it themselves, so there is no doubt either.
        tentative = False
        if intent == "question":
            intent = "general"
    if intent == "planning" and (emotion not in NEGATIVE_EMOTIONS or tentative):
        return "planning", [("planning",)]
    if intent in {"advice", "question"} and state["followup_of_lookup"]:
        # "How can I avoid it?" right after "What is overfitting?": still a
        # question ECHON cannot answer offline, so say so about that subject.
        return "answer_question", [("answer_topic", topic_slot)]
    if intent == "advice" and is_technical(text):
        # "How do I sort a list in Python?" is a how-to ECHON cannot look up,
        # not a life situation: say so instead of giving general advice.
        return "answer_question", [("answer_topic", topic_slot) if state["topic"] else ("answer_question",)]
    short = len(re.findall(r"[\w']+", text or "")) <= FOLLOWUP_TOKENS
    earlier = [turn.get("text") or "" for turn in reversed((history or [])[-2:])] if short else []
    library = match_advice(text, earlier)
    if library and _library_said_recently(library, history):
        library = None
    if intent == "question" and library and (state["last_strategy"] == "advice" or FIRST_PERSON.search(text or "")):
        # "aur agar woh salary ka poochen to?" inside an interview conversation
        # asks for advice even without "what should I do".
        intent = "advice"
    if intent == "advice":
        # A request for help takes priority over any emotional observation.
        opening = [("tentative_reflect",)] if tentative else \
            [("reflect", emotion)] if emotion in NEGATIVE_EMOTIONS else []
        if library:
            return "advice", opening + [("lib", library)]
        return "advice", opening + [("advice_topic", topic_slot) if state["topic"] else ("advice",)]
    if intent == "question" and (emotion not in NEGATIVE_EMOTIONS or tentative) \
            and not interpretation.get("should_mention"):
        if state["topic"].get("en_kind") == "lookup":
            return "answer_question", [("answer_topic", topic_slot)]
        return "answer_question", [("answer_question",)]

    strategy = interpretation.get("response_strategy")
    if interpretation.get("should_mention"):
        return strategy, [(CLARIFY_PHRASES[interpretation["disagreement_type"]],)]
    if strategy == "acknowledge_clarification":
        return strategy, [("accept_clarification",), ("ask", emotion or "neutral")]
    act = (dialogue or {}).get("act")
    if act == "clarification" and history:
        # "I mean the project, not life": take the correction and follow it.
        return "acknowledge_clarification", [("clarified", "topic", topic_slot) if state["topic"]
                                             else ("clarified", "plain")]
    conversational = _conversational_plan(dialogue, emotion, text_uncertain or tentative)
    if conversational:
        return conversational
    if state["own_plan"] and emotion not in NEGATIVE_EMOTIONS:
        # The user proposes their own next step: support it, don't re-advise.
        return "support_plan", [("own_plan", state["own_plan"])]
    casual = _casual_engage(text, intent, intent_detail, emotion, history, dialogue)
    if casual:
        return casual
    if strategy == "respond_cautiously" or emotion is None or _uncertain(fused_emotions):
        return "respond_cautiously", [("clarify_uncertain",)]

    topic = detect_topic(text)
    previous = [turn.get("emotion") for turn in history or [] if turn.get("emotion")]
    last = previous[-1] if previous else None
    if emotion == "happy" and last in NEGATIVE_EMOTIONS:
        return "lifted", [("lifted",)]
    if emotion in NEGATIVE_EMOTIONS and not tentative and last in {"happy", "neutral"} \
            and not state["thread_negative"]:
        # A drop only counts when the conversation was not already negative;
        # inside a sad thread a few neutral "yeah"s in between are not a
        # recovery (see ml.dialogue_state.thread_is_negative).
        # The feeling is acknowledged first; the question comes after.
        return "dropped", [("reflect", emotion), ("ask", emotion)]
    if emotion in NEGATIVE_EMOTIONS and not tentative and len(previous) >= 2 and all(
            earlier in NEGATIVE_EMOTIONS for earlier in previous[-2:]):
        # Third negative turn in a row: comfort, then offer (not impose) action.
        return "comfort_offer", [("comfort",), ("offer",)]

    if history and act in {"information", "emotional_disclosure"}:
        # Inside an ongoing difficult conversation a new detail continues the
        # thread; asking "What's on your mind?" or "What happened?" again
        # ignores what the user just said.
        if state["thread_negative"] and state["still"]:
            return "thread_continue", [("still",)]
        if state["thread_negative"] and tentative:
            return "thread_continue", [("tentative_reflect",), ("thread_ask",)]
        if state["thread_negative"] and emotion == "neutral":
            return "thread_continue", [("thread_ack",), ("thread_ask",)]
        if state["thread_negative"] and emotion in {"angry", "disgust"} and not tentative and act == "information":
            return "thread_continue", [("reflect", emotion), ("thread_ask",)]
        if state["contrast"] and emotion != "happy":
            return "thread_continue", [("contrast",)]

    if tentative:
        # A topic line describes the situation ("health worries are hard to
        # live with"), not a particular emotion, so it stays.
        return "reflect_explore", [("topic_negative", topic) if topic and distress else ("tentative_reflect",),
                                   ("tentative_ask",)]
    # A topic line ("Things with family can affect us very deeply") asserts a
    # problem, so it needs the user's own words of distress, not just a topic
    # word plus a model label: "my parents went out and I'm hungry" is not a
    # family problem.
    if topic and emotion in NEGATIVE_EMOTIONS and distress:
        opening = ("topic_negative", topic)
    elif topic and emotion in POSITIVE_EMOTIONS:
        opening = ("topic_positive", topic)
    else:
        opening = ("reflect", emotion)
    # The user already said what happened ("I failed my driving test"):
    # asking "What happened?" again ignores it.
    ask = ("ask_known", emotion) if intent_detail.get("intent") == "support" and \
        intent_detail.get("event_described") else ("ask", emotion)
    return "reflect_explore", [opening, ask]


def _library_said_recently(key: str, history: list[dict] | None) -> bool:
    """True when this advice was given in the recent replies (in any language):
    the same paragraph twice reads as scripted, so the general advice is used."""
    recent = [turn.get("response") or "" for turn in (history or [])[-RECENT_RESPONSE_WINDOW:]]
    entry = next(item for item in ADVICE if item["key"] == key)
    texts = entry["english"] + entry["urdu_script"] + entry["roman"]
    return any(_said_at(text, recent) >= 0 for text in texts)


def _lookup(language: str, keys: tuple):
    node = PHRASES[language]
    for key in keys:
        if not isinstance(node, dict) or key not in node:
            return None
        node = node[key]
    return node


def _phrase_options(language: str, path: tuple) -> list[str]:
    """Phrase options for a plan part. A part may end with a slot dict
    {"topic": <extract_topic result>}: the phrase is filled with the topic in
    the form that matches the reply language, or replaced by the plain
    fallback phrase when there is none."""
    keys = tuple(key for key in path if not isinstance(key, dict))
    if keys[0] == "lib":
        return advice_options(keys[1], language)
    if keys[0] == "ask_known":
        options = _lookup(language, ("ask", keys[1])) or []
        kept = [option for option in options if not WHAT_HAPPENED.search(option)]
        return kept or options
    slots = next((key for key in path if isinstance(key, dict)), None)
    if slots is None:
        return _lookup(language, keys)
    topic = (slots.get("topic") or {}).get(TOPIC_SCRIPT.get(language, ""))
    options = _lookup(language, keys)
    if not topic or options is None:
        return _lookup(language, TOPIC_FALLBACK[keys[0]])
    return [option.format(topic=topic) for option in options]


def generate_response_plan(
    text: str,
    emotion: str | None,
    language: str,
    history: list[dict] | None = None,
    interpretation: dict | None = None,
    fused_emotions: dict | None = None,
    dialogue: dict | None = None,
    text_uncertain: bool = False,
    emotion_support: str | None = None,
    transcript_uncertain: bool = False,
    feeling: dict | None = None,
) -> dict:
    """Return {"response", "strategy", "reply_emotion"} in the user's language
    and script. reply_emotion is the emotion the reply acted on (see
    planned_emotion); conversation history should carry it so a reading the
    reply did not build on does not steer later turns. `feeling` is the finer
    feeling (ml/feelings.py): its line replaces the general one for the emotion,
    and also the topic's or the cautious one when the user named it."""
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
    strategy, parts = plan_response(text, emotion, history, interpretation, fused_emotions,
                                    dialogue=dialogue, text_uncertain=text_uncertain,
                                    emotion_support=emotion_support,
                                    transcript_uncertain=transcript_uncertain)

    responses = [turn.get("response") or "" for turn in (history or [])]
    recent = responses[-RECENT_RESPONSE_WINDOW:]
    exhausted = all(
        all(_said_at(option, recent) >= 0 for option in _phrase_options(language, path))
        for path in parts
    )
    if exhausted and strategy not in {"crisis", "crisis_checkin", "crisis_comfort", "crisis_listen", "crisis_stay", "empty", "planning", "reflect_explore", "advice",
                                      "answer_question"} | CONVERSATIONAL_STRATEGIES | SOCIAL_STRATEGIES:
        # Asking the same clarifying or comforting line twice in a row reads as
        # scripted; fall back to reflecting and exploring.
        fallback = emotion if emotion in PHRASES["english"]["reflect"] else "neutral"
        strategy, parts = "reflect_explore", [("reflect", fallback), ("ask", fallback)]

    rendered = []
    for path in parts:
        options = _phrase_options(language, path)
        line, named = None, bool(feeling) and feeling["source"] == "words"
        if feeling and (path[0] == "reflect" or named and path[0] in {"topic_negative", "tentative_reflect"}):
            line = FEELING_LINES[language].get(feeling["name"])
        elif named and path[0] in {"ask", "ask_known", "tentative_ask"}:
            line = FEELING_QUESTIONS[language].get(feeling["name"])
        if line and _said_at(line, responses) < 0:
            rendered.append(line)
            continue
        if path[0].startswith("topic_") and all(_said_at(option, recent) >= 0 for option in options):
            # A topic line said recently: reflect the feeling instead.
            reflect = emotion if emotion in PHRASES["english"]["reflect"] else "neutral"
            options = _phrase_options(language, ("reflect", reflect))
        # Least recently used over the whole history the backend keeps (10
        # turns): a wording never used comes first, in bank order; otherwise
        # the one used longest ago. With n wordings a phrase cannot come back
        # within n turns of the same part being used.
        rendered.append(min(options, key=lambda option: (_said_at(option, responses), options.index(option))))
    response = " ".join(rendered)
    question = FEELING_QUESTIONS[language].get((feeling or {}).get("name"))
    if strategy == "crisis_listen" and question and feeling["source"] == "words" and _said_at(question, responses) < 0:
        # "No, I'm just so lonely": thank them, then answer the loneliness.
        thanks = re.split(r"(?<=[.۔])\s", PHRASES[language]["crisis_listen"][0])[0]
        response = f"{thanks} {FEELING_LINES[language][feeling['name']]} {question}"
    if strategy == "crisis":
        response = f"{response} {CRISIS_RESOURCE.get(language, CRISIS_RESOURCE['english'])}"
    intent_detail = (dialogue or {}).get("intent_detail")
    return {"response": response, "strategy": strategy,
            "reply_emotion": planned_emotion(emotion, emotion_support, intent_detail)}


def generate_response(text: str, emotion: str | None, language: str, **context) -> str:
    """Convenience wrapper returning only the response text."""
    return generate_response_plan(text, emotion, language, **context)["response"]
