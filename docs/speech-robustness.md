# Local speech comparison for the Aktobe classroom

Run `python -m core.speech_robustness` from the repository root with the
Windows voice and evaluation dependencies and the local English Vosk model.
The command writes [aggregate counts and case IDs](../research/speech_robustness/summary.json).
No microphone, cloud service, Webots world, live conversation or audio file is used.

## Method

[The catalogue](../core/speech_robustness.py) contains 28 English phrases.
Each phrase has one expected intent, including clarification or no action.
The catalogue covers four safety requests, similar words, corrections,
negations, alternate phrasing and destinations. SAPI generated one mono
16 kHz clip per phrase using Microsoft Zira Desktop. The same clips went to
each decoder, clean and with additive Gaussian noise at nominal 15 and 5 dB
signal-to-noise ratios. The random seed is 42 plus the zero-based phrase
index. The ratio uses the clip RMS before clipping. Endpoint silence is added
after noise. The reference recogniser is vosk-model-small-en-us-0.15 on
Vosk 0.3.45.

| Decoder | Clean | 15 dB | 5 dB | Stop or emergency stop | Wrong actions |
|---|---:|---:|---:|---:|---:|
| Standard VAD, confidence 0.70 | 25/28 | 20/28 | 11/28 | 9/12 | 0/84 |
| No VAD, confidence 0.55 | 25/28 | 22/28 | 10/28 | 8/12 | 0/84 |
| Restricted grammar with VAD | 18/28 | 18/28 | 16/28 | 12/12 | 4/84 |
| Standard plus stop assistance | 25/28 | 21/28 | 13/28 | 12/12 | 0/84 |

The first three score columns count expected intent matches. The optional
secondary decoder accepts only a small set of explicit stop phrases at mean
confidence of at least 0.80. The main decoder still handles full vocabulary
and immediate partial stops. An explicit negation detected by the main decoder
vetoes the secondary proposal. The supplementary path cannot initiate motion,
release a lock or send text to the dialogue model. It is enabled in Aktobe.
Set `TULPAR_STOP_ASSIST=0` to disable it. The original D1 lab uses the original
decoder, including its original threshold and VAD.

## Interpretation

A wrong action is any delivered actionable intent other than the expected
one, including a false stop. A missed command counts as an intent failure.
Silence is correct only for a no-action reference. Word error rate uses the
accepted word stream including deletions for rejected clips. Early stops may
shorten this stream. The summary also gives exact matches, rejections and
process CPU and wall seconds per 28 clips, including decoder setup. These
times are not live response latency. The ungated comparator uses final
results without the partial-stop path, so its score combines several changes.

The comparison tests isolated phrase interpretation before open dialogue,
follow-up state, echo suppression and motor execution. Near-homophones such
as “not” and “nod” remain difficult. Prefer “nod your head” and “hold on”.
Heavy noise still causes substantial losses. This is a development set with
one voice, one noise realisation per condition and no independent holdout.
It does not establish microphone reliability or replace the D1 trials.

## Paired classroom speech checks

Run these separately from Webots timing checks. They use the installed English
SAPI voice, Vosk and local Whisper Small. No dialogue server is needed.

```powershell
python -B tools/free_speech_checks.py --tours --metrics outputs/speech/tours-clean.json
python -B tools/free_speech_checks.py --tours --snr 12 --metrics outputs/speech/tours-noise.json
python -B tools/free_speech_checks.py --asr-only --metrics outputs/speech/general-clean.json
python -B tools/free_speech_checks.py --asr-only --snr 12 --metrics outputs/speech/general-noise.json
```

Two prepared decoders receive the same unpaced PCM in sequence. The baseline
is Vosk with Stop assist. The interactive pipeline uses Vosk and can request
a local second pass. Both run on CPU. The process CPU clock includes worker
threads, so CPU seconds may exceed wall seconds. Each measurement starts
before feeding frames and ends on delivery or timeout. Voice synthesis,
loading, added noise and semantic planning are outside these intervals.
This measures local decoding cost, not the delay heard by a speaker.

Both sets report word edits divided by total reference words. An empty
transcript counts as deleting every word. On the tour set a second score
compares the complete proposed itinerary, including order and gestures.
A silent recogniser cannot earn credit on a negative example. A false
positive is a proposed trip on a negative example. Wrong proposals also
include incorrect destinations on positive examples. No drives are started.
The JSON includes the ordered prompt and label digest, noise seeds, local
model names, timings and counts. The console prints synthetic transcripts.
