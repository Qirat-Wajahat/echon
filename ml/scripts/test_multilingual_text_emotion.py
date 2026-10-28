from transformers import pipeline
import json
from huggingface_hub import hf_hub_download

print("Loading multilingual emotion model (downloads once, then cached)...")
clf = pipeline("text-classification", model="Horizon-Labs/multilingual-emotions-small", top_k=None)
thresholds = json.load(open(hf_hub_download("Horizon-Labs/multilingual-emotions-small", "thresholds.json")))
ekman = json.load(open(hf_hub_download("Horizon-Labs/multilingual-emotions-small", "ekman_mapping.json")))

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
    result = clf(text)[0]
    scores = {r['label']: r['score'] for r in result}

    # Group into the 6 Ekman emotions your audio model already uses
    ekman_scores = {emotion: max(scores[l] for l in labels) for emotion, labels in ekman.items()}
    ekman_sorted = sorted(ekman_scores.items(), key=lambda x: x[1], reverse=True)

    print("Ekman emotions (matching your audio model's categories):")
    for emotion, score in ekman_sorted:
        print(f"  {emotion:10s} {score*100:5.1f}%")

    neutral_score = scores.get("neutral", 0)
    print(f"  {'neutral':10s} {neutral_score*100:5.1f}%")