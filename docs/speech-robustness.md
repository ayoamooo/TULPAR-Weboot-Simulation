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

### Results with a persistent decoder

At revision `89b6206`, Microsoft Zira Desktop supplied both sets. Each
decoder remained loaded between utterances within a set. The second pass
used Whisper Small on four CPU threads with int8 weights. “Median” is
elapsed time per clip and “CPU” is total process time for the whole set.

| Set | Signal | Decoder | Word edits | Median (s) | CPU (s) | Matching plans or controls | Missed trips |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: |
| Tours | Clean | Vosk | 2/126 | 0.218 | 6.06 | 10/12 | 2 |
| Tours | Clean | Hybrid | 0/126 | 0.508 | 30.12 | 12/12 | 0 |
| Tours | 12 dB | Vosk | 11/126 | 0.265 | 7.89 | 5/12 | 7 |
| Tours | 12 dB | Hybrid | 0/126 | 1.640 | 52.80 | 12/12 | 0 |
| General | Clean | Vosk | 5/178 | 0.211 | 9.86 | — | — |
| General | Clean | Hybrid | 4/178 | 1.500 | 59.70 | — | — |
| General | 12 dB | Vosk | 13/178 | 0.219 | 12.42 | — | — |
| General | 12 dB | Hybrid | 13/178 | 1.554 | 95.03 | — | — |

In each tour condition there were eight requested trips and four controls.
Neither decoder proposed a wrong itinerary or a trip for a control. The
hybrid recogniser used Whisper on 5/12 clean and 9/12 noisy clips. It
recovered the missed trips at a higher CPU cost. The noisy examples had
informed the vocabulary hint, so the result measures regression on known
requests. Motion, approval and arrival are tested separately in Webots.

The 18 general phrases were scored for words only. The hybrid recogniser
used Whisper on 10 clean and 17 noisy clips. In noise it withheld one
nine-word utterance after conflicting interpretations of a nod request.
Those nine deletions and four other edits account for the total of 13.
The other three general conditions delivered all 18 transcripts. An early
Stop can shorten a negative instruction and increase word edits while
correctly preventing travel. These figures describe a single synthetic
voice and one noise realisation. They do not predict performance on a
particular microphone or with a different accent.
