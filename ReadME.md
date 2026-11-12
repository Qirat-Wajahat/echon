Command to activate virtual environment:

cd "W:\uni projects\Text Mining Project"
venv\Scripts\activate

cd backend 
uvicorn main:app --reload

cd frontend 
python -m http.server 5500

Open (or refresh) http://127.0.0.1:5500

1. test_audio.py — the absolute basics
Open ml/scripts/test_audio.py (the very first script we wrote). It's the simplest possible example of the whole idea: load a sound file → print a few numbers. Read it top to bottom and make sure you can explain, in your own words, what 'sample rate' and 'RMS energy' mean. If you can explain this file to a friend, you understand the foundation everything else sits on.

2. extract_features.py — the feature function
This is the same idea as file 1, just with more feature types (pitch, MFCCs, zero-crossing rate). Focus on the extract_features() function specifically — it's reused almost identically in three other files, so understanding it once saves you time everywhere else. Ask yourself: 'what does this function take in, and what does it give back?' (answer: a file path in, a list of 33 numbers out).

3. Same logic, applied to the whole dataset
Now you see extract_features() used at scale — looped over 1440 files instead of one. Notice the emotion_map dictionary at the top: this is how the code reads the true emotion label out of each filename. This file's whole job is: turn a folder of audio files into one clean table (features.csv). Nothing new conceptually, just 'do file 2's job, 1440 times, and save the results.'

4. train_model.py — the real ML logic
This is the most conceptually dense file, so save it for after the previous three feel comfortable. Read it in four chunks, in order: (1) load the CSV and re-attach actor names, (2) the GroupKFold loop — this is the 'speaker-independent' logic, the trickiest idea in the whole project, (3) the metrics printed after — accuracy/F1/confusion matrix, (4) the final few lines that train one last model on everything and save it with joblib. Don't move on until you can explain in one sentence why we split by actor instead of by row

5. full_pipeline.py — how it all connects
By now you've seen every underlying piece separately. This file just chains them: load the saved model → extract features from one file → predict → transcribe with Whisper → run the text model → combine both with the weighted-average formula at the bottom. Nothing here is new code you haven't already read — it's assembly. This is the file to walk someone through if you only have time to explain ONE file in a demo.

Shared feature extraction
-------------------------

The 33 acoustic features are implemented once in `ml/audio_features.py`.
The backend, dataset builders, comparison script, and standalone pipeline all
import this shared function so training and inference keep the same feature
order and preprocessing.

RAVDESS rows are generated in one canonical order: actor folders and WAV
filenames are both sorted. Each row in `features.csv` stores its source actor
in the `actor` column, so training and dataset combination use the saved
metadata instead of rebuilding actor IDs from the filesystem.

Audio inference also reports recording quality. Empty, very short, silent,
extremely noisy, and non-voiced recordings receive `quality_flags`; missing
pitch is returned as `null` with `pitch_available: false`. Unreliable audio
is excluded or down-weighted during fusion instead of being treated as a
neutral prediction.

For inference, recordings are processed with overlapping three-second windows
and a 1.5-second hop. Each valid window uses the same 33-feature contract as
the trained model, and the audio probability vector is averaged across valid
windows. This preserves compatibility with the current Random Forest while
allowing recordings longer than three seconds to contribute evidence from the
whole recording. Recordings shorter than one window are padded only for feature
calculation; their quality reliability remains reduced or the audio branch is
disabled when the signal is not trustworthy.

Text analysis uses the cached `Horizon-Labs/multilingual-emotions-small`
model. Text is first identified as English, Urdu script, Roman Urdu,
code-switched, or Hindi (`ml/text_emotion.py`); Urdu is normalized and known
Roman Urdu words are converted to Urdu script (`ml/roman_urdu.py`) because the
model was never trained on Roman Urdu. Its fine-grained labels are scored
against the model's tuned per-label thresholds and normalized into the six
shared emotion labels before fusion.

Speech is transcribed by Whisper with language detection restricted to English
vs Hindustani (Urdu + Hindi pooled), so Urdu speech is always written in Urdu
script rather than Devanagari.

Replies come from a response planner (`ml/responses.py`) grounded in Hill's
Helping Skills model as used by the ESConv emotional-support framework:
tentative reflection and open questions first, gentle clarification when voice
and words disagree, suggestions only when offered with permission, and a fixed
safety reply for self-harm language. It is not clinical advice or open-ended
generative conversation.

Voice/text disagreements are interpreted by `ml/disagreement.py`: only
meaningful, reliable differences (e.g. positive words with a confidently sad
voice) are raised, gently and at most once, and the user's answer is accepted.

Optional LLM replies (`ml/llm_responder.py`): set `ECHON_LLM_ENABLED=1` and
Anthropic credentials (`ANTHROPIC_API_KEY`) to let Claude phrase replies from
the structured analysis; otherwise the planner's replies are used. Enabling it
sends transcripts and recent conversation to Anthropic's API.

The full investigation, per-language evaluation results, and dataset
recommendations are in `docs/ECHON_investigation_report.md`; this round's
implementation report is `docs/ECHON_implementation_report.md`.

For code-switched speech, Whisper is kept in automatic language mode and given
an instruction to preserve English words in Latin script instead of forcing an
Urdu-only retranscription. Automatic speech recognition can still make
language-specific errors, so a production system should evaluate it on a
code-switched speech benchmark before claiming perfect transcription.

Response generation currently uses supportive, non-diagnostic templates with a
narrow planning intent for messages about choosing tasks. A larger response
dataset is not the first fix for transcription or language-routing errors.
If responses are later learned from data, use consented multilingual,
code-switched supportive-dialogue data with safety review, speaker
separation, and evaluation for empathy, factuality, cultural appropriateness,
and crisis escalation. Do not train on unreviewed clinical conversations or
present the system as a psychological diagnostic tool.

Fusion scores are explicitly reported as `uncalibrated_model_score`. The
current 0.60 audio / 0.40 text blend remains a baseline, adjusted by audio
quality, and is not presented as a reliable probability. Run
`ml/scripts/evaluate_calibration.py` for speaker-independent audio Brier and
expected calibration error (ECE) diagnostics. Paired multimodal calibration
remains unvalidated because the project does not currently contain paired
audio/transcript emotion labels.

API safety and privacy
----------------------

`POST /analyze` accepts only supported audio extensions and media types, limits
uploads to 10 MB and recordings to 60 seconds, and converts media through
FFmpeg with a timeout. Invalid media, conversion failures, and model failures
return a structured error containing a request ID without exposing stack traces
or FFmpeg output. Temporary raw and converted files are deleted in every
processing path.

Allowed browser origins are restricted to `http://127.0.0.1:5500` and
`http://localhost:5500` by default. Set `ECHON_ALLOWED_ORIGINS` to a
comma-separated production allowlist before deployment. Logs contain request
IDs and safe processing metadata, not audio or transcript content. The
frontend displays the same retention notice: recordings are temporary, and
ECHON provides emotion estimates rather than clinical diagnoses.