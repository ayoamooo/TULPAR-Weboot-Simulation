# Audio dataset pilot evaluation

This folder contains a reproducible classical baseline for the two audio datasets referenced by the TULPAR report. It evaluates isolated keyword classification and acted vocal-emotion labels using the shared MFCC extractor in `core/audio_features.py`. It does not measure the complete robot, natural-language command recognition, live microphone performance, expression quality, or Raspberry Pi latency.

## Data and permissions

Download the official archives into `data/` (the folder is excluded from Git):

- Speech Commands v0.02 training/validation archive: <https://storage.googleapis.com/download.tensorflow.org/data/speech_commands_v0.02.tar.gz>
- Speech Commands v0.02 official test archive: <https://storage.googleapis.com/download.tensorflow.org/data/speech_commands_test_set_v0.02.tar.gz>
- RAVDESS audio-only speech archive: <https://zenodo.org/records/1188976>

Do not commit the raw audio. RAVDESS is CC BY-NC-SA 4.0. Keep its attribution and non-commercial/share-alike conditions with any permitted derived material.

## Method

The fixed baseline extracts 13 MFCCs per utterance and concatenates their time-wise means and standard deviations (26 values). It standardises features and fits a class-balanced linear SVM with `C=1.0`, random seed 42. Speech Commands uses the ten TFDS target words plus its silence and unknown labels; training and validation paths follow the official lists, and the official test archive is held out. RAVDESS uses all 1,440 speech-only clips and an actor-exclusive split: actors 01–16 train, 17–20 validate, and 21–24 test. No actor occurs in more than one partition.

Reported metrics are accuracy, macro-F1 across the declared classes, unweighted average recall over classes represented in the split, per-class precision/recall/F1/support, and confusion matrices. The test split is used once for final reporting; it is not used to choose the model.

## Run

Install the packages listed in `requirements.txt` into a Python 3.12 environment, then run:

```powershell
python -m pip install -r research/audio_eval/requirements.txt
python research/audio_eval/run_baselines.py
```

The JSON and CSV outputs in `results/` are retained as the local experiment record. Raw datasets and installed dependencies are ignored by Git. Record Python/library versions and archive hashes with every run.

For an exploratory classifier comparison, run:

```powershell
python research/audio_eval/compare_validation_models.py
```

This second script compares lightweight classifiers on the training and validation partitions only. It does not score the held-out test labels and writes `results/validation_model_comparison.json`. Validation metrics are used to inspect trade-offs, not to claim final test performance.

To fit local pilot artifacts for the virtual robot, run:

```powershell
python research/audio_eval/train_models.py
```

This writes `models/speech_commands_v0.02.joblib`, `models/ravdess_emotion.joblib`, and a checksum-bearing `models/manifest.json`. It trains on the published training and validation partitions, leaving the official test splits untouched. The `models/` directory is ignored by Git; model files and raw audio stay local, while the training code and manifest format are version-controlled. Speech Commands represents isolated keyword classification, not free-form speech recognition. RAVDESS represents acted vocal-emotion labels, not a reliable measure of a speaker's internal emotional state. Neither pilot currently controls robot movement or overrides Vosk/LLM interaction; integration requires separate live-microphone evaluation and a safety review.

## Exported model check (8 November 2026)

The exported Speech Commands model was fit on 95,613 official training and validation examples and scored on 4,890 held-out official test examples: 42.47% accuracy, 41.96% macro-F1 and 42.25% UAR. The RAVDESS model was fit on 1,200 clips from actors 01–20 and scored on 240 clips from actors 21–24: 34.58% accuracy, 35.82% macro-F1 and 34.77% UAR. These pilot scores are too limited to justify controlling natural-language movement or treating vocal emotion as ground truth. The artifacts are therefore retained for offline experimentation only; live behavior continues to use Vosk transcription, explicit intent checks, and the local dialogue model.

## Validation-only comparison (21 October 2026)

The initial comparison used the same 26 MFCC summary features. For Speech Commands, LinearSVC achieved 51.2% accuracy, 36.4% macro-F1 and 44.8% UAR; logistic regression achieved 28.8%, 34.0% and 50.3%; HistGradientBoosting achieved 66.9%, 36.9% and 32.8%, respectively. The difference between accuracy and UAR shows that accuracy alone can hide weak class-balanced recognition on this imbalanced dataset. For actor-exclusive RAVDESS validation, RBF SVC achieved 38.8% accuracy, 38.2% macro-F1 and 39.8% UAR, the strongest of the five tested candidates on these validation metrics. No alternative model is selected for deployment on this evidence. The already reported held-out pilot scores remain those of the original LinearSVC baseline.

## Frozen models on synthetic speech

On the Windows development machine, run
`python -B -m research.audio_eval.probe_exports` from the project root. The
probe requires the two original local exports and their manifest under
`research/audio_eval/models`, US English SAPI, Vosk, the voice and evaluation
extras and the baseline dependencies. It checks the two known file hashes
before loading either model. It rejects other exports, including a replacement
accompanied by its own checksum. Do not load an untrusted joblib file.

The probe compares the isolated keyword model and the offline Vosk recogniser
on the same synthetic inputs. Each block has ten target words, eight other
utterances and one second of digital silence. The three blocks use ordinary
speech, a repeat with seeded white noise at 12 dB and a faster voice. The
silent controls are identical. A single keyword must match exactly. A
different keyword is a substitution. Accepting any keyword on a negative
input is a false acceptance. The report separates the Vosk decoder setup
from the compute time for audio and endpoint silence. Neither measurement
estimates time to first speech playback.

The other model assigns an acted-speech label to each of eight synthetic
sentences in the same three conditions. The words stay fixed within each
group. A label change measures sensitivity to rate or noise. The sentences
have no validated emotional labels, so reporting emotion accuracy for
these examples would be misleading.

The local JSON in `outputs/voice/pilot-comparison.json` includes stimulus
and model identifiers, build provenance, per-trial labels and aggregate
scores. Only fixed synthetic examples are used. This code never opens an
input device, calls a hosted service, sends a robot command or saves audio.
The recognition path in the interactive classroom also has optional Whisper
and dialogue handling, so its results are measured separately.

## Interpretation

The 29 December 2026 comparison on runtime `7e0bfd3` covered 57 isolated
inputs. The three silence controls reuse the same zero waveform.

| Measure | Speech Commands pilot | Vosk with the stop decoder |
| --- | ---: | ---: |
| Exact keyword matches | 8/30 | 23/30 |
| Non-keywords accepted as commands | 12/27 | 0/27 |
| Missed Stop inputs | 1/3 | 0/3 |

The RAVDESS pilot changed its predicted class for all eight sentences
when noise was added and for three of eight at a faster rate. All 24
probes used the same synthetic speaker. The test measures sensitivity
to delivery. It provides no reference emotion for a person. Neither
pilot drives a motor, confirms a plan or assigns the operator a mood.
The [integrated review](../../docs/integrated-review.md) provides separate
records for these probes and for continuous speech.

Speech Commands evaluates isolated single-word clips. RAVDESS labels acted North American English emotion. The held-out-actor scores do not establish how well TULPAR recognises natural emotion or communicates emotion with its face and arms. Both dataset-level baselines are independent of the [144 synthetic D1 trials](../../docs/d1-evaluation.md) and the [interactive classroom checks](../../docs/aktobe.md#verification).
