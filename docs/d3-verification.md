# TULPAR 1.0 verification

The evaluation covers a simulated robot in Webots R2025a on one Windows
computer. The [laboratory](d1-evaluation.md) measures repeatable responses.
The [Aktobe classroom](quick-start.md) tests requests that depend on the scene.
The two sets of trials have different inputs and clocks.

The controller, model interfaces, scenes and motion code were tested at
`edabe7a`. The remaining release changes document these results, expose both
acoustic test profiles and package the source. The full laboratory experiment
is `d7c9e03e74bb4abe8c7d8e762fe5d8eb`. The classroom campaign is
`classroom-402f2ccb64`. The [review guide](integrated-review.md) describes
the offline records cited below.

## D1 requirements and D3 evidence

The requirement descriptions summarise D1, pp. 10–11. Each row gives the scope
of the check and the evidence a reviewer can inspect.

| ID | Requirement | Evidence | Limit of the result |
| --- | --- | --- | --- |
| FR1 | Recognise local speech without retaining conversational recordings or transcripts | 120/120 direct responses within 2 s in the laboratory. The paced stream delivered 30/30 turns, with 29 correct on the first attempt. See the microphone checks below. | Synthetic speech. A noisy one-word request needed clarification. |
| FR2 | Interpret a request and resolve its target in the scene | 18/18 rephrased inputs. The classroom test resolved the chair nearest the bookshelf. All 20 laboratory rejection or clarification cases produced the expected response. | Tested English phrasing and mapped objects only. |
| FR3 | Navigate to a specified object and report the movement state | 60/60 laboratory approaches completed. All 13 measured classroom returns ended within the applicable 6 or 8 cm tolerance. The largest return error was 2.75 cm. | The laboratory uses two targets and two starting poses. Classroom returns measure a separate task. |
| FR4 | Coordinate speech, the face and gestures | All 402 required channel signals were present. The largest measured spread across 134 interactions was 200.3 ms. The motion review contains 1,160 joint samples and 12 views. | The Webots playback flag marks speech onset. Perceived synchrony and loudness were not measured. |
| FR5 | Produce a technical event record without conversational content | The 6,007 laboratory events contain timestamps, state, outcome and measurement fields. A schema inspection found no transcript or reply text fields. | The separate test manifest and review examples include synthetic text so that the trials can be repeated. |
| FR6 | Interrupt a task and stop movement while the simulation continues | 10/10 moving stops confirmed in 96 ms of simulation time. The classroom tests also changed a destination during outbound and return travel. | The stop clock starts at brake dispatch. Recognition time is separate. |
| NFR1 | Run speech and dialogue locally and separate training from integrated evaluation | Vosk, local Whisper models, Ollama with Qwen3 4B and the Webots speaker were exercised. Speech Commands and RAVDESS are evaluated separately in the [audio study](../research/audio_eval/README.md). | No public dataset recording drives the integrated tests. Model files must be installed locally. |
| NFR2 | Show the robot and its interaction state in a 3D world | 19/19 classroom checks passed. The panel exposes routes and joint readings. OCR matched all seven saved virtual camera frames on replay. | Saved views come from one virtual classroom. |
| NFR3 | Keep live input on the project computer and exclude it from evidence | The dialogue client restricts model addresses to loopback. The microphone diagnostic retains match flags and timings. The other recorded trials use synthetic speech or typed test fixtures. | This inspection covers the project and its evidence files only. |
| NFR4 | Define timing events and report observation counts | The D1 CSV contains 144 run IDs, 144 response intervals, 134 sets of channel timings and 10 braking intervals. The table below gives denominators and clocks. | Wall time depends on model residency and machine load. |
| NFR5 | Report what the simulation can and cannot establish | The results separate laboratory outcomes, classroom behaviour, acoustic transfer and model probes. | They establish no physical stopping distance, human satisfaction or emotion-recognition accuracy in use. |

## Laboratory timing

Times below are wall seconds from the end of the synthetic stimulus to the
first applicable movement, stop or speech request. The last column uses the
Webots playback flag instead. No listener was involved.

| Group | Within limit | Limit (s) | Median request (s) | Slowest request (s) | Median playback (s) |
| --- | ---: | ---: | ---: | ---: | ---: |
| Direct requests | 120/120 | 2 | 0.562 | 0.593 | 0.589 |
| Warm dialogue | 20/20 | 5 | 2.495 | 3.484 | 2.538 |
| Cold dialogue | 4/4 | 60 | 5.962 | 6.855 | 6.004 |

The 120 direct cases comprised 60 approaches, 30 expressions, 20 rejections
or clarifications and 10 stops. All 144 trials produced the expected
functional outcome. The topic screen matched terms in all 24 dialogue
responses. A term match cannot establish factual accuracy.

All 134 applicable dispatch spreads and all 134 measured onset spreads met
the 250 ms target. The maxima were 4.1 ms and 200.3 ms respectively. Ten
cases required only one channel. Approaches took 17.824–24.000 simulated
seconds. The stop criterion required three successive wheel samples at or
below 0.05 rad/s within 200 ms of simulation time.

## Speech and changes of task

The paced speech test used a synthetic Windows voice at three rates and noise
levels. There were no missing or extra events in the recorded 30-turn run.
The word “Wave” at 12 dB signal-to-noise ratio produced a request to repeat.
The classroom overlap test took 0.468 s from the last detected voice frame
to playback of the chair count. Stop acknowledgement took 0.062 s from
recognition. During destination changes, the elapsed time from the last
voice frame to measured rest was 1.047 s outbound and 1.031 s on return.
The brake-to-rest interval in both cases was 0.096 simulated seconds.

The [opt-in speaker and microphone check](quick-start.md) had two conditions.
They are distinct diagnostics and cannot establish an improvement in the
recogniser. Both used a synthetic voice played through the laptop speakers.

| Condition | Chair count | Gravity question | Interrupt and count | Stop |
| --- | ---: | ---: | ---: | ---: |
| Standard, original wording | No match | 3.141 s | No match | No match |
| Clear, amplified and slower | 0.672 s | 4.281 s | 0.531 s | 0.078 s |

The first three columns start at the last detected voice frame. Stop starts
at recognition. Each condition was run once with audible output. The clear
profile also changes two prompts and accepts equivalent complete questions.
An earlier muted-device attempt yielded no matches and is excluded from
the two audible conditions. No participant speech was collected.

## Endurance and model limitations

Over 3,600.02 wall seconds the classroom completed 104,667 ticks and 60/60
stationary checks. Four synthetic utterances were decoded once and reissued
at one-minute intervals. The 15 open questions had a median dispatch time
of 1.750 s and a maximum of 7.735 s. This run overlapped other audio checks
and does not isolate the cause of the slowest response. The highest sampled
Python controller working set was 178.4 MiB. Webots and the model server
run separately. This exercise did not continuously test microphone capture.

On 30 synthetic isolated words, the trained keyword baseline matched 8 and
Vosk matched 23. The baseline accepted 12 of 27 negatives. Vosk accepted
none of those negatives. The tone classifier changed its label for 8/8
sentences with added noise. Synthetic tone probes have no emotional ground
truth. These observations support keeping the pilot models out of motor
control and avoiding claims about a person's emotional state.
