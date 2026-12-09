import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))
from ml.text_emotion import classify_text, detect_text_language, generate_response

test_sentences = {
    "Urdu - happy": "مجھے یقین نہیں ہو رہا، میں نے امتحان میں ٹاپ کیا ہے",
    "Urdu - sad": "مجھے اپنی دادی بہت یاد آتی ہیں",
    "Urdu - angry": "تم نے پھر جھوٹ بولا، اب مجھ سے بات مت کرنا",
    "Urdu - happy": "آج میرا دن بہت اچھا گزرا، میں بہت خوش ہوں",
    "English - happy": "Today was such a wonderful day, I am so happy.",
    "English - sad": "I'm feeling really down today.",
    "English - angry": "I can't believe this is happening, I'm so frustrated!",
    "English - happy": "I can't believe it, I got the highest marks in the class!",
}

for label, text in test_sentences.items():
    print(f"\n=== {label}: \"{text}\" ===")
    scores, top_emotion, confidence = classify_text(text)
    print(f"Detected language: {detect_text_language(text)}")
    print("Shared emotions (matching the audio model):")
    for emotion, score in sorted(scores.items(), key=lambda x: x[1], reverse=True):
        print(f"  {emotion:10s} {score*100:5.1f}%")
    print(f"Top emotion: {top_emotion} ({confidence*100:.1f}%)")
    print(f"Response: {generate_response(text, top_emotion, detect_text_language(text))}")