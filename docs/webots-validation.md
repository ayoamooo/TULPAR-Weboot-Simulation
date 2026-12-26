# TULPAR validation in Webots

## Scope

The D1 lab and interactive Aktobe classroom use separate code paths.
The lab keeps the original VAD settings, Vosk and fixed trial catalogue.
The classroom enables the more sensitive gate, an optional local Whisper
second pass and interruption handling. The final D1, latency and inspection checks used `c8cb1da`.
The preceding control run on `e84970e` also passed all 144 trials.
The panel measurements used `ed110e4`, before the final microphone-only
playback cue and OCR cross-check. The Windows development machine ran Webots R2025a and local Ollama with
Qwen3 4B. Microsoft Zira generated the English test speech.

## D1 control run

The isolated checkout was clean. The trial list, lab world and Vosk model
hashes matched the preceding control run. Webots ran in fast mode, while
audio frames were paced by a monotonic wall clock. This makes the run useful
for regression testing. Use real-time mode for the formal timing study.
The audit rebuilt the summary from the event stream and checked the result
IDs against all 144 planned trials.

| Group | Functional passes | Median response (s) | Max response (s) | Response target | Channel target |
| --- | ---: | ---: | ---: | ---: | ---: |
| Approach | 60/60 | 0.565 | 0.582 | 60/60 | 60/60 |
| Stop | 10/10 | 0.202 | 0.227 | 10/10 | 10/10 |
| Reject or clarify | 20/20 | 0.555 | 0.568 | 20/20 | 10/10 |
| Expression | 30/30 | 0.506 | 0.572 | 30/30 | 30/30 |
| Warm dialogue | 20/20 | 2.874 | 4.071 | 20/20 | 20/20 |
| Cold dialogue | 4/4 | 7.039 | 8.725 | 4/4 | 4/4 |

The response clock starts at the end of the synthetic stimulus and ends
when the controller requests travel, Stop or speech. The limits are 2 s for
direct requests, 5 s for warm dialogue and 60 s for cold dialogue.
Channel timing compares the controller requests within a 250 ms window.
A dialogue pass verifies a structured reply with matching expression labels.
Semantic correctness would require a separate review of the answers.

All 144 trials registered speaker playback and all required channels were
present. In 134 trials that required multiple channels, the largest gap
between dispatches was 4.58 ms. The remaining ten required only one channel.
All ten Stop trials confirmed stationary wheels within 96 ms of simulated
time after dispatch. Trips took 19.84–27.55 simulated seconds from the
stimulus boundary to arrival. Physical wheel stopping time and the delay
before a person hears a response cannot be inferred from this run.

## Interactive classroom

### Speech and task changes

Nine short and conversational prompts were played at three SAPI rates
(0, +4 and −3). The three conditions were original level, 12% amplitude,
and 20% amplitude with additive noise at 12 dB SNR. The original gate opened
on 79/81 clips. Both misses involved a fast “Stop”. The new gate opened
on 81/81 clips. This measures detection of speech onset only.

The no-speech check used ten one-second clips at each of four noise levels.
The samples were silence and seeded Gaussian noise with standard deviations
100, 500 and 2000 in signed 16-bit PCM units. The loudest ten clips opened
the gate. None of the 40 clips produced a transcript or a request to repeat.

With paced synthetic audio, a question about gravity took 2.344 s from
the final frame marked as speech to Webots playback. A chair count took
0.625 s in quiet and 0.687 s when addressed to the speaking robot.
An early Stop took 0.063 s from recognition to playback. The Stop clock
excludes recognition time. A previous gravity request took 26.86 s with
26.33 s spent after recognition and before dispatch, so a warm run does
not establish a maximum response time.

The second part of the paced check sent a change of destination during a
trip to the bookshelf. TULPAR dropped the old route and waited stationary
for confirmation. A synthetic “Yes” started the new route to the door.
The seat check in a temporary copy also exercised a moved obstacle, replanning,
pause, resume and Stop. The source classroom remained unchanged.

### Speaker-to-microphone diagnostic

A separate, local check played synthetic speech through the laptop speakers
into the microphone without storing audio or transcriptions. The diagnostic
forwarded only recognitions matching the expected question category or Stop.
Other recognitions did not count as responses. This is a small, targeted
test of the acoustic path. It does not evaluate open-ended conversation.

Before the early playback cue, one of three overlapping questions succeeded.
Repeating the same short, long and short prompts with the cue enabled gave
three correct replies with latencies of 0.719, 0.641 and 0.640 s. A subsequent
four-case check gave these results.

| Input | Time to Webots playback | Clock starts at |
| --- | ---: | --- |
| Chair count | 0.703 s | Last frame with detected speech |
| Gravity question | 5.094 s | Last frame with detected speech |
| Addressed interruption asking for a chair count | 0.657 s | Last frame with detected speech |
| Stop during playback | 0.078 s | Early recognition |

The gravity question required a second decode. Recognition took 2.391 s,
planning and dispatch 2.609 s and speaker startup 0.094 s. A previous
acoustic run with first-pass recognition took 2.797 s. The early playback
cue can also silence a reply on unrelated background mentions of a robot.
It does not grant permission to execute a request.

### Camera and movement

The robot approached the red bookshelf, cropped a fresh camera frame,
returned within 2.49 cm and 2.51 degrees of its departure pose and recalled
the same observation. The final frame processing took 4.375 s. In an earlier
trial the vision model assigned a sign to a book title. Attributed lettering
now requires agreement with the independent OCR result and is reported
without assigning it to a book or other surface. On the final trip OCR
did not confirm the lettering. The robot reported uncertainty. This is a
successful return and recall check. Reading the sign remains unreliable.

### Panel and articulation

The same greeting ran three times with the panel closed and three with
it open, in the order off, on, on, off, off, on. These are medians of
three trials per condition. CPU time includes the local telemetry client.

| Panel | Wall time (s) | Process CPU (ms) | Display onset (ms) | Arm onset (ms) | Gaze onset (ms) | Speech onset (ms) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Closed | 3.856 | 109.38 | 0.5 | 80.3 | 217.1 | 38.6 |
| Open | 3.894 | 234.38 | 0.6 | 75.0 | 228.2 | 42.2 |

Each greeting completed. The measured onset spread across all six trials
ranged from 187 to 229 ms. These observations use rendered face frames,
joint sensor changes and the Webots playback flag. The panel requested
more CPU time in this sample. Three pairs do not establish the effect
on other machines or longer interactions.

## Reproduction

Use the [D1 instructions](d1-evaluation.md) for the full catalogue and
[local speech setup](aktobe.md#optional-local-speech-setup) for the classroom.
To duplicate the accelerated control run, use the full profile with the
Webots option `--mode=fast` in place of `--mode=realtime`. Use a dedicated
Ollama instance so cold trials can unload the selected model.

```powershell
python -B -m unittest discover -s tests -q
python -B tools/voice_gate_checks.py
python -B tools/noise_checks.py
python -B tools/classroom_checks.py latency
python -B tools/classroom_checks.py seat
python -B tools/classroom_checks.py roundtrip
python -B tools/classroom_checks.py panel
```

These scripted checks do not open the physical microphone. The acoustic
diagnostic above was run separately using a temporary test harness.
The listed commands use synthetic input. No recordings or live transcripts
are needed. The checks cover one machine and one synthetic speaker. They
cannot establish accuracy across human speakers, accents or microphones.
