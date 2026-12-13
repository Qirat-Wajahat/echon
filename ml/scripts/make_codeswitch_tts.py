"""Build the SYNTHETIC part of the Urdu-English code-switch ASR evaluation set.

Each sentence is written the way ECHON shows code-switched speech: Urdu words in
Urdu script, English words in Latin script. Microsoft Edge's free neural voices
(ur-PK Asad and Uzma) read them; they pronounce the Latin-script words as
English, which gives code-switched audio with an exact reference.

This is synthetic, studio-clean speech from two voices: it measures whether a
decoding strategy keeps English words in Latin script and Urdu words in Urdu
script, NOT how well ECHON copes with real, noisy speakers. Real recordings go
in the same manifest with source "real" (see ml/data/eval/asr_codeswitch/README.md).

The dev split is the only one used to choose decoding settings; test is
scored once per strategy.

Dev-time only (not a runtime dependency):
    python -m venv ttsenv && ttsenv/Scripts/pip install edge-tts
    ttsenv/Scripts/python ml/scripts/make_codeswitch_tts.py
"""

import asyncio
import json
import os

import edge_tts

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
OUT_DIR = os.path.join(ROOT, "ml", "data", "eval", "asr_codeswitch")
VOICES = ("ur-PK-AsadNeural", "ur-PK-UzmaNeural")

SENTENCES = {
    "dev": [
        "آج میرا presentation تھا اور میں بہت nervous تھا۔",
        "میں نے laptop پر assignment submit کر دی ہے۔",
        "کل weekend ہے تو ہم movie دیکھنے جائیں گے۔",
        "میرے phone کی battery بہت جلدی ختم ہو جاتی ہے۔",
        "boss نے meeting cancel کر دی، اب میں free ہوں۔",
        "یار traffic اتنی زیادہ تھی کہ میں late ہو گیا۔",
        "مجھے coffee چاہیے، آج بہت tired feel ہو رہا ہے۔",
        "ہمارا project deadline سے پہلے complete ہو گیا۔",
    ],
    "test": [
        "میں ابھی office سے گھر پہنچا ہوں۔",
        "آج university میں ہمارا quiz تھا۔",
        "اس نے مجھے message کیا لیکن میں نے reply نہیں کیا۔",
        "میرا internet connection بہت slow ہے۔",
        "ہم نے dinner کے لیے pizza order کیا ہے۔",
        "teacher نے کہا کہ exam next week ہوگا۔",
        "مجھے یہ song بہت پسند ہے، really amazing ہے۔",
        "کیا تم نے وہ new series دیکھی ہے؟",
        "میرا interview کل صبح دس بجے ہے۔",
        "امی نے کہا کہ shopping کے لیے mall چلتے ہیں۔",
        "Honestly، مجھے سمجھ نہیں آ رہا کہ کیا کروں۔",
        "میں gym جانا چاہتا ہوں لیکن time نہیں ملتا۔",
        "ہماری team نے match جیت لیا۔",
        "اس software update کے بعد system بہت fast ہو گیا ہے۔",
        "Right now میں اپنے room میں بیٹھا ہوں۔",
        "آج weather بہت nice ہے، چلو walk پر چلتے ہیں۔",
    ],
}


async def synthesize(sentence, voice, path, attempts=5):
    """The free service closes connections when called quickly: retry with backoff."""
    for attempt in range(1, attempts + 1):
        try:
            await edge_tts.Communicate(sentence, voice).save(path)
            await asyncio.sleep(1.5)
            return
        except edge_tts.exceptions.EdgeTTSException:
            if os.path.exists(path):
                os.remove(path)
            if attempt == attempts:
                raise
            await asyncio.sleep(5 * attempt)


async def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    rows = []
    for split, sentences in SENTENCES.items():
        for index, sentence in enumerate(sentences, 1):
            for voice in VOICES:
                speaker = voice.split("-")[2].replace("Neural", "").lower()
                name = f"syn_{split}_{index:02d}_{speaker}.mp3"
                path = os.path.join(OUT_DIR, name)
                if not os.path.exists(path) or os.path.getsize(path) == 0:
                    await synthesize(sentence, voice, path)
                rows.append({"file": name, "reference": sentence, "category": "mixed", "split": split,
                             "speaker": f"tts_{speaker}", "source": "synthetic_edge_tts",
                             "reference_verified": True})
    manifest = os.path.join(OUT_DIR, "manifest_synthetic.json")
    with open(manifest, "w", encoding="utf-8") as handle:
        json.dump(rows, handle, ensure_ascii=False, indent=1)
    print(f"{len(rows)} clips -> {OUT_DIR}")


if __name__ == "__main__":
    asyncio.run(main())
