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