# Task 2: Emotion Recognition from Speech

**Student:** Santhosh Devappa Dubari (CA/DF1/516584) | CodeAlpha Machine Learning Internship

## Objective
Classify the emotion in a speech utterance (neutral, calm, happy, sad, angry, fear) from acoustic features.

## Dataset — honesty note
The standard RAVDESS speech-emotion corpus is ~24 GB and cannot be bundled here. This submission therefore uses a clearly-labelled **synthetic demo dataset**: 720 generated voice-like harmonic utterances (120 per emotion) whose pitch, energy, tempo and spectral shape follow known emotion patterns, with wide random variation and noise so classes overlap realistically.

The **pipeline is the real one**: waveform -> MFCC-style mel-cepstral features (13 coefficients, mean + std) + spectral centroid + zero-crossing rate + RMS energy + dominant frequency (30 features) -> classifier -> evaluation. To run on real speech, load RAVDESS WAV files and pass each waveform to the same `extract_features()` function. The accuracy below measures separability of the synthetic classes, not real-world speech performance.

## Approach
1. Generate synthetic utterances per emotion with randomised pitch/energy/tempo/brightness.
2. Extract 30 acoustic features per utterance (numpy/scipy, mel filterbank + DCT).
3. Stratified 80/20 split; compare Logistic Regression, Decision Tree, Random Forest.

## Results (real run on synthetic data, see results.txt)
| Model | Accuracy | Precision (macro) | Recall (macro) | F1 (macro) |
|---|---|---|---|---|
| Logistic Regression | **0.8542** | 0.8550 | 0.8542 | 0.8529 |
| Decision Tree | 0.7292 | 0.7365 | 0.7292 | 0.7263 |
| Random Forest | 0.8472 | 0.8599 | 0.8472 | 0.8484 |

Angry/fear are recognised best; calm vs neutral/sad confuse most — the same pattern reported on real corpora.

## Run
```bash
pip install -r ../requirements.txt
python emotion_recognition.py
```
Outputs: `results.txt`, `waveforms.png`, `emotion_results.png`, `feature_importance.png`.
