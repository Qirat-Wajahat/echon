from transformers import pipeline

print("Loading text emotion model (downloads once, ~300MB, then cached)...")
classifier = pipeline(
    "text-classification",
    model="j-hartmann/emotion-english-distilroberta-base",
    top_k=None  # return scores for ALL emotions, not just the top one
)

transcript = "Well, I finally passed my exam and I am really happy."

print(f"\nAnalyzing: \"{transcript}\"\n")
results = classifier(transcript)[0]

# Sort by confidence, highest first
results_sorted = sorted(results, key=lambda x: x['score'], reverse=True)

print("Text emotion probabilities:")
for r in results_sorted:
    bar_length = int(r['score'] * 30)
    bar = "█" * bar_length + "░" * (30 - bar_length)
    print(f"  {r['label']:10s} {bar} {r['score']*100:.1f}%")
 
    