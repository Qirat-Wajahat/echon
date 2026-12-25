"""Draw the figures for the project report from the measured results.

    python ml/scripts/make_report_figures.py            # all figures
    python ml/scripts/make_report_figures.py face       # only names containing "face"

Every number is read from ml/reports/*.json, so a figure can never disagree
with the results. Output: docs/figures/*.png (200 dpi, white background).
Captions and explanations: docs/REPORT_FIGURES.md.
"""

import glob
import json
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
REPORTS = os.path.join(ROOT, "ml", "reports")
OUT = os.path.join(ROOT, "docs", "figures")
EMOTIONS = ("angry", "disgust", "fearful", "happy", "neutral", "sad")

INK, SOFT, GRID = "#191919", "#666666", "#e6e6e6"
BLUE, ORANGE, AQUA, BEFORE = "#257de0", "#f47230", "#00b894", "#b4b4b4"
BLUES = LinearSegmentedColormap.from_list("blues", ["#ffffff", "#cce3fd", "#84b9f3", "#338ced", "#1b64be", "#0e3d7e"])

plt.rcParams.update({
    "font.family": ["Segoe UI", "DejaVu Sans"], "font.size": 11, "text.color": INK, "axes.labelcolor": SOFT,
    "axes.edgecolor": GRID, "xtick.color": SOFT, "ytick.color": SOFT, "axes.titlesize": 12.5,
    "axes.titleweight": "bold", "axes.titlelocation": "left", "axes.titlepad": 14, "axes.titlecolor": INK,
    "axes.spines.top": False, "axes.spines.right": False, "axes.spines.left": False, "axes.axisbelow": True,
    "xtick.major.size": 0, "ytick.major.size": 0, "legend.frameon": False, "savefig.dpi": 200,
    "savefig.bbox": "tight", "savefig.pad_inches": 0.2, "figure.facecolor": "white",
})


def load(name):
    with open(os.path.join(REPORTS, name + ".json"), encoding="utf-8") as handle:
        return json.load(handle)


def percent_axis(ax, top, step=20):
    ax.set_ylim(0, top)
    ax.set_yticks(range(0, int(top) + 1, step), [f"{v}%" for v in range(0, int(top) + 1, step)])
    ax.grid(axis="y", color=GRID, linewidth=0.8)


def grouped(ax, names, series, top, digits=1, width=None, errors=None):
    """Side-by-side bars with the value on top of each. series: {label: (values, colour)}"""
    width = width or 0.76 / len(series)
    for k, (label, (values, colour)) in enumerate(series.items()):
        x = np.arange(len(names)) + (k - (len(series) - 1) / 2) * width
        # The tiny addition makes 56.65 round up to 56.7, as in the write-ups.
        shown = [np.nan if v is None else 100 * v + 1e-6 for v in values]
        bars = ax.bar(x, shown, width * 0.92, color=colour, label=label)
        for i, (bar, v) in enumerate(zip(bars, shown)):
            if np.isnan(v):
                ax.text(x[i], 1.2, "not\nmeasured", ha="center", va="bottom", fontsize=8, color=SOFT)
                continue
            above = v
            if errors is not None:
                low, high = errors[k][i]
                ax.plot([x[i], x[i]], [100 * low, 100 * high], color=INK, linewidth=1.2)
                above = 100 * high
            ax.text(x[i], above + top * 0.012, f"{v:.{digits}f}%", ha="center", va="bottom", fontsize=9.5, color=INK)
    ax.set_xticks(range(len(names)), names, color=INK)
    percent_axis(ax, top)


def guessing(ax, value):
    ax.axhline(100 * value, color=SOFT, linewidth=1, linestyle=(0, (4, 3)))
    ax.text(1.01, 100 * value, f"guessing\n{100 * value:.0f}%", transform=ax.get_yaxis_transform(),
            ha="left", va="center", fontsize=8.5, color=SOFT, linespacing=1.2)


def legend_above(ax, columns=3):
    ax.legend(loc="lower left", bbox_to_anchor=(-0.01, 0.99), ncols=columns, fontsize=10, handlelength=1, handleheight=1,
              columnspacing=1.6, borderaxespad=0.1)
    ax.set_title(ax.get_title(loc="left"), pad=32)


def wilson(p, n, z=1.96):
    middle = (p + z * z / (2 * n)) / (1 + z * z / n)
    half = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return middle - half, middle + half


def heatmap(ax, counts, title, first=True):
    counts = np.array(counts, float)
    share = counts / counts.sum(axis=1, keepdims=True)
    ax.imshow(share, cmap=BLUES, vmin=0, vmax=1)
    for i in range(6):
        for j in range(6):
            ax.text(j, i, f"{100 * share[i, j]:.0f}", ha="center", va="center", fontsize=10,
                    color="white" if share[i, j] > 0.5 else INK, fontweight="bold" if i == j else "normal")
    ax.set_xticks(range(6), EMOTIONS, rotation=40, ha="right", rotation_mode="anchor", color=INK)
    ax.set_yticks(range(6), EMOTIONS if first else [""] * 6, color=INK)
    ax.set_xticks(np.arange(-.5, 6), minor=True)
    ax.set_yticks(np.arange(-.5, 6), minor=True)
    ax.grid(which="minor", color="white", linewidth=2)
    ax.tick_params(which="minor", size=0)
    ax.spines["bottom"].set_visible(False)
    ax.set_xlabel("What the model said")
    if first:
        ax.set_ylabel("The real emotion")
    ax.set_title(title)


# ---------- Diagrams ----------
def box(ax, x, y, w, h, title, detail="", colour=BLUE, strong=False):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=0.9", linewidth=1.3,
                                edgecolor=colour, facecolor=colour if strong else "white"))
    ink, soft = ("white", "white") if strong else (INK, SOFT)
    lines = detail.count("\n") + 1 if detail else 0
    ax.text(x + w / 2, y + h / 2 + (lines * 0.95 + (0.5 if lines > 3 else 0) if lines else 0), title, ha="center", va="center", fontsize=10.5,
            fontweight="bold", color=ink)
    if detail:
        ax.text(x + w / 2, y + h / 2 - 1.35, detail, ha="center", va="center", fontsize=8.6, color=soft, linespacing=1.35)


def arrow(ax, start, end, bend=0.0, label=None, at=None):
    ax.add_patch(FancyArrowPatch(start, end, arrowstyle="-|>", mutation_scale=11, linewidth=1.2, color=SOFT,
                                 connectionstyle=f"arc3,rad={bend}", shrinkA=1, shrinkB=1))
    if label:
        ax.text(*at, label, fontsize=9, color=INK, ha="center", va="center",
                bbox={"facecolor": "white", "edgecolor": "none", "pad": 1.5})


def canvas(width, height, size):
    fig, ax = plt.subplots(figsize=size)
    ax.set_xlim(0, width)
    ax.set_ylim(0, height)
    ax.axis("off")
    return fig, ax


def architecture():
    fig, ax = canvas(120, 62, (13, 6.6))
    for x, name in ((9, "INPUT"), (36.5, "READING"), (66, "UNDERSTANDING"), (92, "REPLY"), (112.7, "OUTPUT")):
        ax.text(x, 60, name, ha="center", fontsize=9.5, color=SOFT, fontweight="bold")
    box(ax, 1, 42, 16, 9, "Voice", "browser microphone", AQUA)
    box(ax, 1, 25, 16, 9, "Typed text", "chat box", AQUA)
    box(ax, 1, 6, 16, 9, "Face (optional)", "camera or infrared", AQUA)
    box(ax, 24, 47, 25, 9, "Voice emotion", "Whisper encoder +\nlinear classifier")
    box(ax, 24, 34.5, 25, 9, "Speech to text", "Whisper small; Urdu-trained\nWhisper; Groq Whisper")
    box(ax, 24, 21, 25, 9, "Words to emotion", "mmBERT-small, 28 labels +\nrules for named feelings")
    box(ax, 24, 6, 25, 9, "Face to expression", "MediaPipe + small network,\ninside the browser")
    box(ax, 57, 43, 18, 13, "Fusion", "six emotions, weighted\nby how much each\nsignal can be trusted", ORANGE)
    box(ax, 57, 24.5, 18, 11, "Finer feeling", "lonely, guilty,\nproud, stressed...", ORANGE)
    box(ax, 57, 6, 18, 13, "Safety and meaning", "despair or danger first;\nthen topic, intent and\nearlier turns", ORANGE)
    box(ax, 82.5, 20, 19, 22, "Reply planner", "chooses the kind of reply:\ncomfort, listen, advise, joke.\nGroq words it, or ECHON's\nown phrases. Safety replies\nare always ECHON's own.", ORANGE)
    box(ax, 107, 36, 11.5, 10, "Text", "in the user's\nlanguage", AQUA)
    box(ax, 107, 21, 11.5, 10, "Voice", "Kokoro,\nECHON's own", AQUA)
    box(ax, 107, 6, 11.5, 10, "Echo", "the character\nreacts", AQUA)
    arrow(ax, (17, 48), (24, 51.5)); arrow(ax, (17, 45), (24, 39.5)); arrow(ax, (17, 29.5), (24, 26.5))
    arrow(ax, (17, 10.5), (24, 10.5)); arrow(ax, (36.5, 34.5), (36.5, 30))
    arrow(ax, (49, 51.5), (57, 50.5)); arrow(ax, (49, 28), (57, 45)); arrow(ax, (49, 25.5), (57, 29.5))
    arrow(ax, (49, 13), (57, 43.6)); arrow(ax, (49, 22.5), (57, 14))
    arrow(ax, (66, 43), (66, 35.5)); arrow(ax, (75, 48), (82.5, 38)); arrow(ax, (75, 30), (82.5, 31))
    arrow(ax, (75, 13), (82.5, 24))
    arrow(ax, (101.5, 34), (107, 40)); arrow(ax, (101.5, 29), (107, 26.5)); arrow(ax, (101.5, 24), (107, 12))
    ax.text(12.5, 2, "Camera pictures stay on the user's device. Only a few numbers are sent.", fontsize=9, color=SOFT)
    return fig


def safety_flow():
    fig, ax = canvas(110, 52, (11.4, 5.6))
    box(ax, 36, 41, 38, 9, "A message arrives", "checked before any other rule", AQUA)
    box(ax, 1, 22, 31, 11, "Exhaustion or despair", "\"I can't go on anymore\"", ORANGE)
    box(ax, 39.5, 22, 31, 11, "Clear danger", "wants to die, is not safe,\nor fears for someone else", "#dc3c3d")
    box(ax, 78, 22, 31, 11, "Ordinary sadness", "\"I feel really low today\"", BLUE)
    box(ax, 1, 3, 31, 12, "Comfort + one question", "too much right now, or thoughts\nof ending your life? No number,\nonly a small link", ORANGE)
    box(ax, 39.5, 3, 31, 12, "Comfort + safety", "\"Are you safe right now?\"\n1122 and trained listeners\nare shown", "#dc3c3d")
    box(ax, 78, 3, 31, 12, "Understand, then ask", "names the feeling and asks;\nadvice only if wanted", BLUE)
    arrow(ax, (46, 41), (18, 33)); arrow(ax, (55, 41), (55, 33)); arrow(ax, (64, 41), (92, 33))
    for x in (16.5, 55, 93.5):
        arrow(ax, (x, 22), (x, 15))
    arrow(ax, (32, 9), (39.5, 9))
    ax.text(35.7, 12.6, "if yes", ha="center", fontsize=9, color=INK)
    return fig


# ---------- Charts ----------
def training_data():
    voice, face = load("voice_model_v3"), load("face_model")
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 2.7), gridspec_kw={"wspace": 0.42})
    for ax, title, names, values in (
            (axes[0], f"Voice: {sum(voice['clips'].values()):,} recordings, {voice['speakers']} speakers",
             ("CREMA-D (English)", "UrduSER (Urdu)", "RAVDESS (English)"), [voice["clips"][k] for k in ("cremad", "urduser", "ravdess")]),
            (axes[1], f"Face: {sum(face['train_photos'].values()):,} training photos", ("FER2013", "RAF-DB"),
             [face["train_photos"][k] for k in ("fer2013", "raf_db")])):
        y = np.arange(len(names))[::-1]
        ax.barh(y, values, 0.55, color=BLUE)
        for yy, v in zip(y, values):
            ax.text(v + max(values) * 0.015, yy, f"{v:,}", va="center", fontsize=10)
        ax.set_yticks(y, names, color=INK)
        ax.set_xticks([])
        ax.set_xlim(0, max(values) * 1.15)
        ax.set_ylim(-0.6, len(names) - 0.4)
        ax.spines["bottom"].set_visible(False)
        ax.set_title(title)
    return fig


def voice_before_after():
    new, old = load("voice_model_v3")["results"], load("audio_eval")["cross_validation"]
    fig, ax = plt.subplots(figsize=(8.6, 4.3))
    ax.set_title("Voice emotion on speakers the model never heard")
    grouped(ax, ("UrduSER (Urdu)", "RAVDESS (English)", "CREMA-D (English)"), {
        "Earlier model (Random Forest)": ([old["urdu"]["accuracy"], old["english"]["accuracy"], None], BEFORE),
        "New model": ([new[c + "_clean"]["accuracy"] for c in ("urduser", "ravdess", "cremad")], BLUE),
        "New model, noisy recordings": ([new[c + "_noisy"]["accuracy"] for c in ("urduser", "ravdess", "cremad")], ORANGE)}, 80)
    ax.set_ylabel("Accuracy, six emotions")
    ax.set_xlim(-0.55, 2.55)
    guessing(ax, 1 / 6)
    legend_above(ax)
    return fig


def voice_confusion_counts():
    """Counts from the held-out predictions; kept in ml/reports because the
    embeddings they come from are too large for the repository."""
    source = os.path.join(ROOT, "ml", "data", "external", "voice_emb", "out_of_fold.npz")
    path = os.path.join(REPORTS, "voice_confusion.json")
    if os.path.exists(source):
        sys.path.insert(0, ROOT)
        from ml.voice_emotion import LABELS
        assert tuple(LABELS) == EMOTIONS
        with np.load(source, allow_pickle=True) as data:
            guess, truth, corpus = data["clean"].argmax(1), data["label"].astype(str), data["corpus"].astype(str)
        counts = {"labels": list(EMOTIONS), "how": "rows: real emotion, columns: prediction; speakers held out"}
        for name in ("urduser", "ravdess", "cremad"):
            table = np.zeros((6, 6), int)
            for t, g in zip(truth[corpus == name], guess[corpus == name]):
                table[EMOTIONS.index(t), g] += 1
            counts[name] = table.tolist()
        with open(path, "w", encoding="utf-8") as handle:
            json.dump(counts, handle, indent=1)
    return load("voice_confusion")


def voice_confusion():
    counts = voice_confusion_counts()
    fig, axes = plt.subplots(1, 2, figsize=(10.4, 5), gridspec_kw={"wspace": 0.08})
    heatmap(axes[0], counts["urduser"], "Urdu (UrduSER, 3,000 clips)")
    heatmap(axes[1], counts["cremad"], "English (CREMA-D, 7,442 clips)", first=False)
    fig.text(0.5, -0.09, "Percent of each real emotion. The diagonal is correct.", ha="center", color=SOFT, fontsize=10)
    return fig


def face_confusion():
    report = load("face_model")
    fig, axes = plt.subplots(1, 2, figsize=(10.4, 5), gridspec_kw={"wspace": 0.08})
    heatmap(axes[0], report["raf_db_test"]["confusion"], f"Clear photos (RAF-DB, {report['raf_db_test']['photos']:,})")
    heatmap(axes[1], report["fer2013_test"]["confusion"], f"Small grey photos (FER2013, {report['fer2013_test']['photos']:,})", first=False)
    fig.text(0.5, -0.09, "Percent of each real emotion. The diagonal is correct.", ha="center", color=SOFT, fontsize=10)
    return fig


def emotions_by_signal():
    voice = np.array(voice_confusion_counts()["urduser"], float)
    recall = np.diag(voice) / voice.sum(1)
    face = np.array(load("face_model")["raf_db_test"]["confusion"], float)
    fig, ax = plt.subplots(figsize=(9.4, 4.2))
    ax.set_title("How often each emotion is recognised")
    grouped(ax, EMOTIONS, {"Voice (UrduSER)": (list(recall), BLUE), "Face (RAF-DB)": (list(np.diag(face) / face.sum(1)), ORANGE)}, 100, digits=0)
    ax.set_ylabel("Share recognised")
    legend_above(ax)
    return fig


def fusion_weight():
    report = load("fusion_paired_eval")
    points = sorted((float(k), 100 * v["accuracy"]) for k, v in report["by_audio_weight"].items())
    x, y = zip(*points)
    fig, ax = plt.subplots(figsize=(8, 4.2))
    ax.set_title("How much the voice should count against the words")
    ax.plot(x, y, color=BLUE, linewidth=2, marker="o", markersize=7, markeredgecolor="white", markeredgewidth=1.5)
    for xx, yy, text, dx, dy, side in ((x[0], y[0], f"words alone {y[0]:.1f}%", 12, -4, "left"),
                                       (x[-1], y[-1], f"voice alone {y[-1]:.1f}%", 0, -20, "right")):
        ax.annotate(text, (xx, yy), textcoords="offset points", xytext=(dx, dy), ha=side, fontsize=10)
    used = report["deployed_weights"]["audio"]
    ax.plot([used], [100 * report["deployed_confidence_balanced"]["accuracy"]], "o", markersize=12, color=ORANGE,
            markeredgecolor="white", markeredgewidth=2, zorder=5)
    ax.annotate(f"used in ECHON: {100 * report['deployed_confidence_balanced']['accuracy']:.1f}%",
                (used, 100 * report["deployed_confidence_balanced"]["accuracy"]), textcoords="offset points",
                xytext=(0, 14), ha="center", fontsize=10, fontweight="bold")
    ax.set_xlabel("Share given to the voice (the rest goes to the words)")
    ax.set_xticks([0, 0.2, 0.4, 0.6, 0.8, 1], ["0", "0.2", "0.4", "0.6", "0.8", "1"])
    ax.set_xlim(-0.03, 1.03)
    percent_axis(ax, 60, 10)
    ax.set_ylabel(f"Accuracy on {report['n']:,} Urdu clips")
    guessing(ax, 1 / 6)
    return fig


def three_signals():
    report = load("three_signals_eval")
    keys = (("text", "Words"), ("face", "Face"), ("voice", "Voice"), ("voice+text", "Voice +\nwords"),
            ("voice+text+face", "Voice + words\n+ face"))
    values = [report[k]["report"]["accuracy"] for k, _ in keys]
    ranges = [wilson(report[k]["report"]["accuracy"], report[k]["report"]["clips"]) for k, _ in keys]
    fig, ax = plt.subplots(figsize=(8.4, 4.4))
    ax.set_title("Combining signals on Urdu/Hindi video clips")
    grouped(ax, [name for _, name in keys], {"accuracy": (values, BLUE)}, 80, width=0.6, errors=[ranges])
    for bar in ax.patches[:3]:
        bar.set_color("#84b9f3")
    ax.set_ylabel("Accuracy, four emotions")
    ax.set_xlim(-0.5, 4.5)
    guessing(ax, 0.25)
    clips = report["voice"]["report"]["clips"]
    ax.text(-0.5, -17, f"{clips} clips ({report['face']['report']['clips']} for the face alone). Lines show the 95% range.", fontsize=9.5, color=SOFT)
    return fig


def urdu_speech():
    report = load("urdu_asr_eval")
    before, now = report["Whisper small (before)"], report["Urdu-trained small, 1 wording"]
    fig, ax = plt.subplots(figsize=(6.8, 4.2))
    ax.set_title(f"Mistakes when writing down spoken Urdu ({now['clips']} recordings)")
    grouped(ax, ("Words wrong", "Letters wrong"), {
        "Before: Whisper small": ([before["word_error_rate"], before["character_error_rate"]], BEFORE),
        "Now: trained further on Urdu": ([now["word_error_rate"], now["character_error_rate"]], BLUE)}, 60, width=0.34)
    ax.set_ylabel("Lower is better")
    legend_above(ax, 2)
    return fig


def speech_engines():
    report = load("asr_groq_turbo_test")
    local, auto, groq = (report[k] for k in ("local_whisper_small_S2_selected", "local_whisper_small_S0_auto",
                                             "groq_whisper_large_v3_turbo_selected"))
    clips = report["clips"]
    fig, ax = plt.subplots(figsize=(8, 4.2))
    ax.set_title("Words wrong by language and speech engine")
    grouped(ax, [f"English\n({clips['english']} clips)", f"Mixed Urdu-English\n({clips['mixed']} clips)", f"Urdu\n({clips['urdu']} clips)"], {
        "Whisper small (before the Urdu model)": ([auto["english"]["wer"], local["mixed"]["wer"], local["urdu"]["wer"]], BEFORE),
        "Groq Whisper large v3 turbo": ([groq[k]["wer"] for k in ("english", "mixed", "urdu")], BLUE)}, 70)
    ax.set_ylabel("Lower is better")
    legend_above(ax, 2)
    return fig


def finer_feelings():
    sys.path.insert(0, ROOT)
    from ml.feelings import MODEL_FEELINGS
    labels = load("feelings_eval")["labels"]
    rows = []
    for label, setting in MODEL_FEELINGS.items():
        name = setting[0] if isinstance(setting, (tuple, list)) else label
        result = labels[label]["test"] if label in labels else None
        if result:
            rows.append((result["precision"], result["said"], name))
    rows.sort()
    fig, ax = plt.subplots(figsize=(8, 4.8))
    ax.set_title("Finer feelings: how often ECHON is right when it hears one")
    y = np.arange(len(rows))
    ax.barh(y, [100 * r[0] for r in rows], 0.62, color=BLUE)
    for yy, (precision, said, _) in zip(y, rows):
        ax.text(100 * precision + 1, yy, f"{100 * precision + 1e-6:.0f}%", va="center", fontsize=10)
        ax.text(1.5, yy, f"heard {said} times", va="center", fontsize=8.5, color="white")
    ax.set_yticks(y, [r[2] for r in rows], color=INK)
    ax.set_xlim(0, 108)
    ax.set_xticks([0, 25, 50, 75, 100], ["0%", "25%", "50%", "75%", "100%"])
    ax.grid(axis="x", color=GRID, linewidth=0.8)
    ax.spines["bottom"].set_visible(False)
    return fig


def text_by_language():
    dev, held = (load(f"text_eval_v4_{part}")["author_set_emotion"] for part in ("dev", "heldout"))
    names = (("english", "English"), ("urdu", "Urdu"), ("code_switched", "Mixed"), ("roman_urdu", "Roman Urdu"))
    fig, ax = plt.subplots(figsize=(8.6, 4.3))
    ax.set_title("Reading emotion from typed messages")
    grouped(ax, [name for _, name in names], {
        "Messages used while building": ([dev[k]["deployed"]["accuracy"] for k, _ in names], BEFORE),
        "Messages kept aside": ([held[k]["deployed"]["accuracy"] if k in held and held[k]["deployed"]["n"] >= 20 else None for k, _ in names], BLUE)}, 100, digits=0)
    ax.set_ylabel("Accuracy, 30 messages each")
    ax.set_xlim(-0.55, 3.55)
    guessing(ax, 1 / 6)
    legend_above(ax, 2)
    return fig


def roman_urdu_experiment():
    before, after = load("roman_adapter_before"), load("roman_adapter_after")
    names = (("text_eval_heldout/roman_urdu", "ECHON messages,\nRoman Urdu"), ("text_eval_heldout/code_switched", "ECHON messages,\nmixed"),
             ("ediref_val_balanced", "TV dialogue\n(EDiReF)"))
    fig, ax = plt.subplots(figsize=(8, 4.3))
    ax.set_title("An experiment that did not help: extra Roman Urdu training")
    grouped(ax, [f"{name} ({before[k]['n']})" for k, name in names], {
        "Without (used in ECHON)": ([before[k]["accuracy"] for k, _ in names], BLUE),
        "With the trained add-on (rejected)": ([after[k]["accuracy"] for k, _ in names], BEFORE)}, 80)
    ax.set_ylabel("Accuracy on unseen text")
    ax.set_xlim(-0.55, 2.55)
    guessing(ax, 1 / 6)
    legend_above(ax, 2)
    return fig


FIGURES = (architecture, safety_flow, training_data, voice_before_after, voice_confusion, face_confusion, emotions_by_signal,
           fusion_weight, three_signals, urdu_speech, speech_engines, finer_feelings, text_by_language, roman_urdu_experiment)

if __name__ == "__main__":
    os.makedirs(OUT, exist_ok=True)
    wanted = sys.argv[1] if len(sys.argv) > 1 else ""
    for number, draw in enumerate(FIGURES, 1):
        if wanted in draw.__name__:
            figure = draw()
            figure.savefig(os.path.join(OUT, f"{number:02d}_{draw.__name__}.png"))
            plt.close(figure)
            print(f"{number:02d}_{draw.__name__}.png")
