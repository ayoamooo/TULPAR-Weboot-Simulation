# TULPAR · From voice request to observable action

This plan extends the interactive Aktobe world. D1 section 3.6 defines the research question and acceptance criteria. The primary result remains a technical evaluation of speech, motion, expressions and gesture in Webots. The lab's 144 synthetic runs remain a separate, versioned experiment. A successful classroom demonstration cannot replace those runs.

## Demonstration to aim for

An operator can ask what the class is studying. TULPAR identifies a plausible source, asks permission before inferred travel, approaches the screen using the current room layout, waits for its head to settle and reads a fresh frame. It reports what it could read and can explain the topic on request. Moving a chair changes what the robot reports about the room and can change its route. Stop always interrupts. The operator chooses the requests and their order.

## Implementation order and exit checks

| Stage | Implementation | Evidence required before closing the stage |
| --- | --- | --- |
| 1. Spatial memory · FR2, FR3, NFR2 | Sample the 28 registered objects while idle and moving. Compare pose changes with a stable baseline, reject jitter and coalesce drag updates. Keep a bounded session history. Distinguish a map change from a lidar return or a camera observation. | Move a chair in Webots, ask what moved and where it used to be. Check displacement against simulated coordinates. Verify a stationary scene remains quiet and a route still replans. |
| 2. Active inspection · FR1–4, FR6 | Let a free-form request select a registered source. Ask before driving when the destination is inferred. Turn, approach, settle, read the heading and carry the observation into the next dialogue turn. Never execute instructions in observed text. | Verify a readable slide, a changed title, unreadable input, a request without permission, an interruption and an expired inference. Verify that a follow-up explanation only speaks and makes an expressive gesture. |
| 3. Instrument panel · FR3–5, NFR2–4 | Show the Webots floor map, actual heading, route, lidar, camera, measured joints, speech playback, task and recent changes. Keep the panel optional and read-only. Use a bounded update rate, separate rendering from control and close resources on shutdown. | Inspect an actual Webots run at idle, during navigation and during a wave. Verify stale data indications, no transcript in telemetry and Stop with the panel closed. |
| 4. Expressive interaction · FR4 | Combine a gaze shift, face, arm pose and short response using a common interaction event. Align spontaneous nods to speech playback, suppress them when driving or inspecting, and bound joint velocities. Add recovery cues for uncertainty and failures. | Measure actual joint onset, display change and speaker playback separately from command dispatch. Test transitions, interruptions, neutral recovery and tabletop lock. |
| 5. Speech robustness · FR1, FR2, FR6 | Compare the current Vosk pipeline against alternatives on the same synthetic utterances. Include similar words, paraphrases, corrections, negation and noisy inputs. Require clarification for ambiguous intent. Evaluate Speech Commands and RAVDESS offline before considering any integration. | Report recognition and task success separately, with false actions, rejection rate and local CPU/GPU cost. The dedicated Stop path must remain independent of language and emotion models. |
| 6. Digital twin and evaluation · FR5, NFR4–5 | Extend the live map into an articulated view driven by joint readings. Compare intended and measured trajectories and add per-channel timing diagrams. Freeze a supplementary synthetic classroom manifest, record revision and model configuration, then run the unchanged D1 baseline separately. | Report valid counts, missing channels, response distributions, failure causes and paired conditions with the panel on and off. Publish reproducible commands. Keep classroom extensions separate from D1 results. |

## Measurement and safety contract

- The D1 controller targets are 2 s for direct actions, 5 s for warm dialogue and 60 s for cold dialogue. Report dispatch spread and measured onset spread separately against 0.25 s. Record the first valid response separately from completion of navigation or model generation. Record wall time and simulation time separately.
- Local English speech and dialogue only. No recruited participants, hardware trials, stored live audio, transcripts or operator profiling. Keep live visual observations and dialogue context in memory for the session. Persist technical events and synthetic-only evaluation artefacts.
- Supervisor coordinates are privileged simulator data. The camera is the virtual robot's camera. A synthetic tone label cannot establish a person's feelings. Navigation remains bounded to known places and actions, with sonar, lidar, emergency stop and tabletop interlocks.
- Keep the controller thread responsible for all Webots calls. Model workers may only return validated plans or observations. Discard stale responses after cancellation. A sensor or model failure must never authorise new travel.
- Each change gets unit tests, a Webots smoke check when applicable, a separate Git commit and CI verification. Report checks still outstanding. See [current controls](aktobe.md), [design sources](classroom-references.md) and [D1 protocol](d1-evaluation.md).

## Latest validation

On 29 December 2026, `640be80` passed all 19 classroom checks and
144 real-time lab trials. See the [integrated results](validation-2026-12-29.md)
for speech errors, camera readings and movement timing.

## Earlier validation

On 28 December 2026 revision `d3b66cd` passed all 19 classroom checks
and the unchanged 144-trial D1 catalogue. All 134 multi-channel trials
met the 250 ms limit for both dispatch and measured onset. One classroom
itinerary required a fresh utterance. The [Webots validation report](webots-validation.md)
gives timings, earlier failures, camera limitations and reproduction steps.
For operating instructions see the [Aktobe guide](aktobe.md).

| Stage | Evidence and limits |
| --- | --- |
| Spatial memory | The chair displacement check below uses simulator coordinates. The `seat`, `relative` and `tour` checks exercise moving targets, ordering, interruption, map changes and return error. |
| Inspection | The `slide` and `alternate` checks read two different headings. The `conversation` check interrupts a pending explanation. Unit tests cover rejection and missing frames. Small text on objects can remain unreadable. |
| Instruments | The optional panel shows the map, camera, route, current task and measured joints. See the [paired measurements](webots-validation.md#panel-and-articulation) for overhead. |
| Expressive interaction | Playback starts the speech beat. The D1 event audit separates actuation requests from display, joint and speaker observations. A successful cue cannot establish how an observer interprets it. |
| Speech | The [paired synthetic checks](speech-robustness.md#paired-classroom-speech-checks) measure word errors, itinerary proposals and local processing cost. The [audio baselines](../research/audio_eval/README.md) remain offline. Stop has a separate recognition path. |
| Digital twin and evaluation | Live joint plots compare targets with sensor readings. Each classroom run records a manifest of its isolated inputs. The [D1 exporter](d1-evaluation.md) creates an offline trial explorer and CSV from the raw lab archive. |

## First integration checkpoint

At this checkpoint stages 1–3 were working and stage 4 had a playback-triggered nod. The body twin, broader speech comparison and formal evaluation came later.

In a disposable Webots copy we moved CHAIR_1L_1 from (0.076, −2.159) to (−1.30, −0.39) metres. The instrument panel measured 2.24 m. TULPAR rounded this to 2.2 m in speech, identified the centre aisle and recalled the prior desk. The first wide-angle OCR attempt misread the title. A second run using camera zoom read “Gravitation” and restored the original field of view. An explanation followed a separate question.

In a subsequent smoke check, Windows SAPI generated seven phrases in memory. The VAD and Vosk decoder delivered all seven expected transcripts after normalising case and punctuation. The test fed completed recognition results to the controller between utterances. It checked the live read-only endpoint, the 181 lidar samples, six joints and camera image. Stop interrupted the final approach before the queued wave. Confirmation followed the controller stop command by 0.096 simulated seconds in that single case. This excludes speech recognition latency and cannot establish a general response-time result.

To repeat the checks, use the following inputs in order after moving the chair. Wait until speech finishes between turns. Send Stop during motion.

1. What changed in the room?
2. Where was it before?
3. What are we studying today?
4. Yes please.
5. Can you explain that?
6. Go to the back of the room and wave.
7. Stop.

The standalone interactive replay uses a separate text-driven synthetic run in which the robot completed the wave. The replay contains numerical samples and simulated camera images, with no speech track. It is not the seven-phrase Stop run.


## Local classroom checkpoint, 22 December 2026

The controller now closes superseded interactions, gives explicit head commands
priority over speech glances, and reports missing channels separately from
measured onset spread. Six paired command and sensor traces and an onset chart
are visible on J. The [speech comparison](speech-robustness.md) covers four
decoders. The classroom uses the stop-only secondary recogniser by default.
The dialogue worker preloads the configured Ollama model locally on classroom
startup. Direct commands and Stop do not wait for model generation.

A separate Webots check used SAPI clips and one persistent Vosk decoder in a
temporary copy with no microphone. Each completed transcript entered the
controller queue after the previous speech guard. The following ten turns
were recognised in that run.

1. Go to the door or the windows.
2. The door.
3. How much farther?
4. Actually go to the board and wave.
5. Do not go to the board.
6. What model are you using?
7. I need a better view of the slides. Could you take me closer?
8. Yes.
9. Stop.
10. Wave.

The robot waited for a destination, reported 2.5 metres remaining at that
instant, replaced the route, cleared its queue on cancellation, and named
the configured local model. Qwen3 suggested the screen and waited for
confirmation. The Stop clip used 5 dB nominal SNR and seed 42. Stop cancelled
the approach. A separate wave completed. The local panel exposed six joint
commands, six measurements and a simulated camera frame. A 40.58 s telemetry
replay contains 317 samples. Clip decoding was not paced to wall time, so this
run provides no end-to-end latency estimate. It tests neither a physical
microphone nor general conversational accuracy. The later panel trials and
D1 runs are reported separately in the validation report.
