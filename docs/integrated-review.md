# Reviewing TULPAR offline

Extract the whole ZIP and open `index.html` in a browser. All links stay
inside the folder. The report works offline and needs no running simulator.
The [interactive classroom](quick-start.md) remains a separate program.

- **Decisions** shows the decoded input and the actual route proposal for five
  requests. Select **Two stops** to see whether the robot needed a repeat.
  Open the conversation for six typed follow-ups after an interruption.
- **Voice** separates recognition, processing and speaker startup. The Stop
  shortcut has its own clock. A request for repetition counts as a delivered
  turn and an incorrect first attempt.
- **Vision** compares the original observation with a fresh OCR reading of the
  saved frame. The details list the five timed inspection reports. A successful
  return to the start does not imply a successful reading.
- **Motion** links each of fourteen stills to a sample from six Webots encoders.
  The left and right indications use the measured bearings to the windows
  and door. Compare the corresponding arm, head and wheel readings.
  Select a joint, then click the graph or move the slider with the arrow keys.
  The photograph stays at its labelled time. The cursor shows the measured
  and requested angles at the chosen sample.
- **Trials** opens the classroom checks or the D1 records. Search for a trial ID
  such as `dialogue-2-4` to inspect response and coordination separately.
- **Records** provides the CSV, JSON files and an inventory of SHA-256 checksums.

## Collect a new set

Use one clean Git revision throughout. The measurements use Windows, Webots
R2025a, the English SAPI voice, local Vosk, both [Whisper models](aktobe.md#optional-local-speech-setup),
[English OCR](aktobe.md#reading-the-screen) and a dedicated local Ollama server.
The [pilot comparison](../research/audio_eval/README.md#frozen-models-on-synthetic-speech)
needs the two original, trusted model exports. Local weights and recordings
are excluded from Git. The checks below do not open a microphone.

If needed, start a dedicated server in a separate PowerShell window after
installing the two local Ollama models. Use a free loopback port. The cold
D1 trials unload the local dialogue model.

~~~powershell
$env:OLLAMA_HOST = "http://127.0.0.1:11437"
$env:OLLAMA_NO_CLOUD = "true"
$env:OLLAMA_NUM_PARALLEL = "1"
ollama serve
~~~

Use another PowerShell window at the project root for the measurements.
Match the server address above. Run one measurement at a time and check
that it finishes before starting the next.

```powershell
$env:TULPAR_OLLAMA_URL = "http://127.0.0.1:11437"
$env:TULPAR_OLLAMA_MODEL = "qwen3:4b"
$env:TULPAR_VISION_MODEL = "qwen2.5vl:3b"
python -B -m unittest discover -s tests -q
$env:QA_CAMERA = "1"
python -B tools/classroom_checks.py all
$env:QA_CAMERA = $null
python -B tools/classroom_checks.py robot
.\RUN-D1-CHECKS.cmd full
```

### Optional endurance check

Run `python -B -m tools.classroom_checks active-smoke` for two route
replacements. Use `python -B -m tools.classroom_checks active` for 60
cycles at approximately one per minute. Keep the local dialogue server
running throughout. The controller answers a question, begins a return
trip, holds position for a replacement confirmation, changes destination
and stops during its gesture. Every other cycle includes pause and resume.
The question and stop come from synthetic speech decoded once at setup.
Navigation requests enter the controller as text. This checks sustained
control and cancellation, separately from microphone or recognition quality.

Read `active.json` for cycle timings, post-stop displacement and controller
memory. Only a completed run writes `active-summary.json`. The memory
measurement excludes Webots and the separate inference server.

### Sustained speech recognition

Close Webots and use a fresh path for each run. Run the following commands
one at a time. The second replays the same inputs while the local dialogue
model interprets independent text requests. No plan is sent to a controller.

```powershell
python -B -m tools.voice_endurance --out outputs/voice/solo
python -B -m tools.voice_endurance --with-planner --out outputs/voice/concurrent
```

Each run keeps the recognisers loaded for 100 blocks of 16 synthetic
utterances. Five SAPI rates and four noise conditions are repeated with
five seeds in a fixed shuffled order. The clean condition has no added
noise, so its repetitions measure timing variation. Add `--blocks 2` for
a short check. Compare `summary.json` with the block records in
`voice.jsonl` and the independent requests in `planner.jsonl`. Recognition
times cover correct turns only, from the end of the synthesised clip to
the decoder result. Keep misses, duplicates and incorrect intents in the
denominator. These figures do not measure the loudspeaker or microphone.

### Assemble the records

The classroom launcher prints a campaign folder. The separate robot check
prints another folder containing `motion.json` and its stills. D1 writes
`logs/<experiment-id>` in its checkout. Use the actual three paths below.
Run the [D1 audit](d1-evaluation.md#build-a-reviewable-report) on the original
real-time experiment. Keep the failed attempts as separate records.
The pilot probe replaces its standard output file. Preserve any previous
copy of that JSON before starting a new comparison.

```powershell
$room = ".tmp/classroom-<campaign>"
$robot = ".tmp/check-robot-<run>"
$lab = "logs/<experiment-id>"
$record = "outputs/review-$(Get-Date -Format yyyyMMdd-HHmmss)"
python -B -m tools.vision_replay $room --out "$record/camera.json"
python -B -m tools.continuous_voice --evidence --out "$record/speech.json"
python -B -m tools.continuous_voice --evidence --rephrases --out "$record/rephrases.json"
python -B -m research.audio_eval.probe_exports
Copy-Item -LiteralPath outputs/voice/pilot-comparison.json -Destination "$record/pilot.json"
python -B -m tools.review_bundle `
  --classroom $room --robot $robot --lab $lab `
  --reader "$record/camera.json" --pilot "$record/pilot.json" `
  --stream "$record/speech.json" --rephrases "$record/rephrases.json" `
  --output "$record/TULPAR"
```

The exporter requires the same clean revision for the simulator records,
reader, both continuous speech probes and the pilot comparison. It checks the experiment summary against its
events, matches each replay to its camera pixels, checks the sensor traces
and recalculates the recognition counts. Each speech probe captures its
revision and a fingerprint of the utterances, order, pauses and noise
settings. Use a fresh output
directory. The exporter checks every archived file against its source and
leaves both the extracted folder and the ZIP available.

The bundle contains selected synthetic exchanges, virtual images and
measurements. Raw logs, machine settings, training recordings and model
weights stay outside the archive. The checksum list detects accidental file
changes. It does not authenticate the origin of a result.
