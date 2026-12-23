"""
Task 2: Emotion Recognition from Speech
CodeAlpha Machine Learning Internship
Student: Santhosh Devappa Dubari (CA/DF1/516584)

IMPORTANT - DATASET HONESTY NOTE:
The standard RAVDESS speech-emotion dataset is ~24 GB of audio, too large to
bundle/download for this submission. This script therefore generates a
SYNTHETIC demo dataset: harmonic voice-like waveforms whose pitch, energy,
tempo and spectral shape differ per emotion (happy / sad / angry / neutral /
fear / calm), then extracts real acoustic features (MFCC-style mel-cepstral
coefficients, spectral centroid, zero-crossing rate, RMS energy, dominant
frequency) with numpy/scipy and trains classifiers on them.
The pipeline (feature extraction -> classification -> evaluation) is exactly
the one used on real speech; only the audio source is synthetic, so the
accuracy below measures separability of the synthetic classes, NOT real-world
speech emotion performance. To use real data, replace generate_dataset()
with WAV loading (e.g. RAVDESS) and keep extract_features() unchanged.
Models compared: Logistic Regression, Decision Tree, Random Forest.
"""
import os
import numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.fft import dct
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (accuracy_score, precision_score, recall_score, f1_score,
                             confusion_matrix, ConfusionMatrixDisplay, classification_report)

HERE = os.path.dirname(os.path.abspath(__file__))
SR = 16000                      # sample rate (Hz)
EMOTIONS = ["neutral", "calm", "happy", "sad", "angry", "fear"]
# pitch(Hz), pitch variation, energy, tempo(Hz tremolo), brightness(harmonic decay)
PARAMS = {
    "neutral": (130, 0.03, 0.50, 2.0, 0.45),
    "calm":    (110, 0.02, 0.35, 1.2, 0.35),
    "happy":   (210, 0.12, 0.75, 4.5, 0.60),
    "sad":     (95,  0.02, 0.30, 0.8, 0.25),
    "angry":   (180, 0.08, 0.95, 6.0, 0.80),
    "fear":    (240, 0.18, 0.65, 8.0, 0.55),
}

def synth_utterance(emotion, rng, dur=1.2):
    pitch, pvar, energy, tempo, bright = PARAMS[emotion]
    pitch *= rng.uniform(0.72, 1.35); energy *= rng.uniform(0.6, 1.3); tempo *= rng.uniform(0.6, 1.5); bright = float(np.clip(bright*rng.uniform(0.6,1.5),0.1,0.95))
    t = np.arange(int(SR * dur)) / SR
    f0 = pitch * (1 + pvar * np.sin(2 * np.pi * tempo * t) + rng.normal(0, 0.01, len(t)))
    phase = 2 * np.pi * np.cumsum(f0) / SR
    wave = sum((bright ** k) * np.sin((k + 1) * phase + rng.uniform(0, 0.3)) for k in range(8))
    envelope = np.sin(np.pi * t / dur) ** 0.7 * (0.8 + 0.2 * np.sin(2 * np.pi * tempo * t))
    wave = wave * envelope + rng.normal(0, 0.06, len(t))
    return (energy * wave / (np.max(np.abs(wave)) + 1e-9)).astype(np.float32)

def mfcc_like(wave, n_mfcc=13, n_mels=26, frame=512, hop=256):
    frames = [wave[i:i+frame] * np.hanning(frame)
              for i in range(0, len(wave) - frame, hop)]
    spec = np.abs(np.fft.rfft(np.array(frames), n=frame, axis=1)) ** 2
    freqs = np.fft.rfftfreq(frame, 1 / SR)
    mel = lambda f: 2595 * np.log10(1 + f / 700)
    inv_mel = lambda m: 700 * (10 ** (m / 2595) - 1)
    pts = inv_mel(np.linspace(mel(80), mel(SR / 2), n_mels + 2))
    fb = np.zeros((n_mels, len(freqs)))
    for j in range(n_mels):
        fb[j] = np.clip(np.minimum((freqs - pts[j]) / (pts[j+1] - pts[j] + 1e-9),
                                   (pts[j+2] - freqs) / (pts[j+2] - pts[j+1] + 1e-9)), 0, 1)
    log_mel = np.log(spec @ fb.T + 1e-9)
    return dct(log_mel, type=2, axis=1, norm="ortho")[:, :n_mfcc]

def extract_features(wave):
    mfcc = mfcc_like(wave)
    spec = np.abs(np.fft.rfft(wave)); freqs = np.fft.rfftfreq(len(wave), 1 / SR)
    centroid = float((freqs * spec).sum() / (spec.sum() + 1e-9))
    zcr = float(np.mean(np.abs(np.diff(np.sign(wave))) > 0))
    rms = float(np.sqrt(np.mean(wave ** 2)))
    dom_freq = float(freqs[np.argmax(spec)])
    return np.concatenate([mfcc.mean(0), mfcc.std(0), [centroid, zcr, rms, dom_freq]])

FEATURE_NAMES = ([f"mfcc_mean_{i}" for i in range(13)] + [f"mfcc_std_{i}" for i in range(13)]
                 + ["spectral_centroid", "zero_crossing_rate", "rms_energy", "dominant_freq"])

def main():
    rng = np.random.default_rng(42)
    X, y, examples = [], [], {}
    for label, emotion in enumerate(EMOTIONS):
        for i in range(120):                       # 120 synthetic utterances / emotion
            wave = synth_utterance(emotion, rng)
            if i == 0: examples[emotion] = wave
            X.append(extract_features(wave)); y.append(label)
    X, y = np.array(X), np.array(y)
    print(f"Synthetic dataset: {X.shape[0]} utterances, {X.shape[1]} acoustic features, "
          f"{len(EMOTIONS)} emotions {EMOTIONS}")

    # Waveform plot (one example per emotion)
    fig, axes = plt.subplots(2, 3, figsize=(12, 5), sharex=True)
    for ax, emotion in zip(axes.ravel(), EMOTIONS):
        w = examples[emotion]
        ax.plot(np.arange(len(w)) / SR, w, lw=0.5, color="#2D4734")
        ax.set_title(emotion); ax.set_xlabel("seconds")
    fig.suptitle("Synthetic Speech Waveforms by Emotion (demo dataset)")
    plt.tight_layout(); plt.savefig(os.path.join(HERE, "waveforms.png"), dpi=150)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y)
    models = {
        "Logistic Regression": make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000)),
        "Decision Tree": DecisionTreeClassifier(max_depth=8, random_state=42),
        "Random Forest": RandomForestClassifier(n_estimators=300, random_state=42, n_jobs=-1),
    }
    lines, results, fitted = [], {}, {}
    for name, model in models.items():
        model.fit(X_train, y_train)
        pred = model.predict(X_test)
        m = dict(accuracy=accuracy_score(y_test, pred),
                 precision=precision_score(y_test, pred, average="macro", zero_division=0),
                 recall=recall_score(y_test, pred, average="macro", zero_division=0),
                 f1=f1_score(y_test, pred, average="macro", zero_division=0))
        results[name], fitted[name] = m, model
        line = (f"{name:22s} Acc={m['accuracy']:.4f} Prec(macro)={m['precision']:.4f} "
                f"Rec(macro)={m['recall']:.4f} F1(macro)={m['f1']:.4f}")
        print(line); lines.append(line)

    best = max(results, key=lambda k: results[k]["accuracy"])
    pred = fitted[best].predict(X_test)
    lines.append(f"\nBest model by accuracy: {best} ({results[best]['accuracy']:.4f})")
    print(lines[-1])
    report = classification_report(y_test, pred, target_names=EMOTIONS)
    print("\nClassification report (best model):\n", report)
    lines.append("\nClassification report (best model):\n" + report)

    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    ConfusionMatrixDisplay(confusion_matrix(y_test, pred),
                           display_labels=EMOTIONS).plot(ax=axes[0], cmap="Purples", colorbar=False)
    axes[0].set_title(f"Confusion Matrix - {best}"); axes[0].tick_params(rotation=30)
    names = list(results); accs = [results[n]["accuracy"] for n in names]
    axes[1].barh(names, accs, color="#5B4A8A"); axes[1].set_xlim(0, 1.05)
    axes[1].set_xlabel("Accuracy"); axes[1].set_title("Model Accuracy Comparison")
    for i, a in enumerate(accs): axes[1].text(a + 0.01, i, f"{a:.3f}", va="center")
    plt.tight_layout(); plt.savefig(os.path.join(HERE, "emotion_results.png"), dpi=150)

    imp = pd.Series(fitted["Random Forest"].feature_importances_,
                    index=FEATURE_NAMES).sort_values(ascending=False).head(10)
    plt.figure(figsize=(9, 5)); imp[::-1].plot(kind="barh", color="#5B4A8A")
    plt.title("Top 10 Acoustic Feature Importances (Random Forest)"); plt.tight_layout()
    plt.savefig(os.path.join(HERE, "feature_importance.png"), dpi=150)
    print("\nTop features:\n", imp.round(4).to_string())
    lines.append("\nTop 10 features:\n" + imp.round(4).to_string())

    with open(os.path.join(HERE, "results.txt"), "w") as f:
        f.write("Task 2: Emotion Recognition from Speech\n"
                "Dataset: SYNTHETIC demo dataset (720 generated utterances, 6 emotions) - "
                "see README honesty note. RAVDESS not bundled due to size.\n\n"
                + "\n".join(lines) + "\n")

if __name__ == "__main__":
    main()
