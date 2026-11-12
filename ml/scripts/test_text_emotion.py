import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))
from ml.text_emotion import classify_text, detect_text_language

transcript = "Well, I finally passed my exam and I am really happy."

print(f"\nAnalyzing: \"{transcript}\"\n")
results, top_emotion, confidence = classify_text(transcript)
results_sorted = sorted(results.items(), key=lambda x: x[1], reverse=True)

print("Text emotion probabilities:")
for label, score in results_sorted:
    bar_length = int(score * 30)
    bar = "█" * bar_length + "░" * (30 - bar_length)
    print(f"  {label:10s} {bar} {score*100:.1f}%")
print(f"Language: {detect_text_language(transcript)}")
print(f"Top emotion: {top_emotion} ({confidence*100:.1f}%)")
 
    