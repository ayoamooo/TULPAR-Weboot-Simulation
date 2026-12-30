# TULPAR validation in Webots

## Scope

The [D1 laboratory](d1-evaluation.md) uses its original voice gate, Vosk
and a fixed catalogue of 144 trials. The [Aktobe classroom](aktobe.md#verification)
uses a separate gate, optional local Whisper and interruption handling. A
successful laboratory run cannot establish how well the robot follows a
new instruction during a classroom trip. The two experiments have separate
denominators and clocks.

The Windows machine ran Webots R2025a and local Ollama with Qwen3 4B.
Microsoft Zira produced English speech in memory. The current automated
checks used no microphone. The historical acoustic test is identified below.

**29 December 2026.** The [new integrated run](validation-2026-12-29.md)
on `640be80` passed 19 classroom checks and 144 laboratory trials.
The [offline review](integrated-review.md) includes the camera observations,
speech probes and sensor traces. The detailed tables for earlier experiments
below retain their original measurements.

**28 December 2026.** The same simulator revision, `d3b66cd`, passed
[144 laboratory trials](#real-time-d1-comparisons) in real time and
[19 classroom checks](#interactive-classroom-checks) in separate runs.
The recorded observations cover a single machine and one synthetic
English voice. The classroom required one clarification. Two inspections
of the bookshelf failed to verify its small lettering.

## Real-time D1 comparisons

Each run used a clean checkout, seed 42, the same 144-trial manifest
(`5582b45ae1fa35…`), lab world (`16a6a217f963f2…`) and Vosk model
(`396538645cd783…`). The [offline exporter](d1-evaluation.md#build-a-reviewable-report)
matched the summary against the event log. “Response” measures time from the
end of the synthetic stimulus to the controller request. “Dispatch” compares
the required requests within 250 ms. “Observed” applies the same interval
to the corresponding speaker, display and arm signals. Ten single-channel
trials have no spread. A dialogue pass checks structure and expression
labels. It cannot establish that every generated explanation is correct.

| Revision | Tasks | Response | Dispatch | Observed | Largest observed gap |
| --- | ---: | ---: | ---: | ---: | ---: |
| `a74cdb6` | 144/144 | 144/144 | 134/134 | 127/134 | 598.1 ms |
| `89b6206` | 144/144 | 144/144 | 134/134 | 133/134 | 278.8 ms |
| `d3b66cd` | 144/144 | 144/144 | 134/134 | 134/134 | 216.5 ms |
| `7e0bfd3` | 144/144 | 144/144 | 134/134 | 134/134 | 200.6 ms |
| `640be80` | 144/144 | 144/144 | 134/134 | 134/134 | 209.9 ms |

The first run exceeded the onset limit on seven neutral gestures.
Starting a small palm opening
at playback reduced the maximum neutral spread from 598.1 to 204.6 ms.
In the second run the first warm dialogue showed a face change at 2.056 s,
playback at 2.303 s and arm motion at 2.335 s. This led to staging the
conversational face on the output frame that processes the speech command.
In the third run that trial (`dialogue-2-4`) registered speech at 3.989 s,
the face at 3.990 s and movement at 4.030 s. The spread fell to 40.9 ms,
although the response itself took longer to begin.
The log definitions, thresholds and input order stayed fixed.

### D1 results by task

Experiment `9c97d2563fc34887b6e32ca0888896aa` used a clean checkout of `d3b66cd`
and a dedicated local model server. All times below use the end of
the synthetic input as their origin. The response limit applies to
the first request for travel, stopping or speech, depending on the
task. Playback is the first report of an active Webots speaker.
All times in the table are wall-clock seconds.

| Task | Passed | Limit | Median response | Longest response | Median playback | Latest playback |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Approach | 60/60 | 2 | 0.568 | 0.593 | 0.597 | 0.627 |
| Stop | 10/10 | 2 | 0.204 | 0.241 | 0.244 | 0.280 |
| Reject or clarify | 20/20 | 2 | 0.565 | 0.578 | 0.592 | 0.622 |
| Expression | 30/30 | 2 | 0.492 | 0.537 | 0.516 | 0.559 |
| Warm dialogue | 20/20 | 5 | 3.738 | 4.784 | 3.799 | 4.853 |
| Cold dialogue | 4/4 | 60 | 7.916 | 9.936 | 7.961 | 10.043 |

The event audit matched **402 expected onsets** to the first spoken
response in each trial. These comprised 144 speaker signals, 134 face
updates and 124 arm movements. The median dispatch spread was 1.40 ms
and the largest was 6.15 ms. For the 134 multi-channel trials the
observed spread had a median of 56.9 ms and a 95th percentile of
185.5 ms using the nearest rank. The widest gap occurred in
`expression-neutral-2-3`. The remaining ten trials requested speech alone.

All 60 approaches reached their targets in 17.696–23.968 simulated
seconds from the end of the input. No rejection, expression or dialogue
trial started travel. The ten Stop trials took 0.249–0.340 wall-clock
seconds from input end to confirmed rest (median 0.297 s). Once the
controller commanded a stop, the three required low-speed readings
took 0.096 simulated seconds in each trial, within the 0.200 s limit.

## Interactive classroom checks

The 28 December `d3b66cd` campaign (`classroom-310f45890b`) passed **19 of 19**
checks in one sequence. The offline exporter verified the recorded
source revision, input bundles and outcomes. Each check starts a new
simulation. The suite mixes paced speech, other synthetic utterances,
typed turns, sensor faults and measurements. One spoken itinerary
required a clarification. The total does not measure first-attempt
recognition accuracy or the reliability of a physical microphone.

### Paced voice and route changes

In the `d3b66cd` classroom run, the launcher requested a local Qwen3 4B
preload in parallel with Webots. Both processes exited successfully in
the latency check. Each row represents one synthetic turn. The intervals
are wall-clock seconds. Recognition includes waiting for end of speech.
Decision time ends when the controller requests speech. Playback starts
when Webots reports that the speaker is active.

| Turn | Clock starts at | Recognition | Decision | Speaker | Total to playback |
| --- | --- | ---: | ---: | ---: | ---: |
| First question about gravity | Last voiced frame | 0.469 | 1.547 | 0.156 | 2.172 |
| Chair count | Last voiced frame | 0.562 | 0.031 | 0.094 | 0.687 |
| Chair count during speech | Last voiced frame | 0.593 | 0.032 | 0.031 | 0.656 |
| Stop during speech | Early recognition | — | 0.047 | 0.016 | 0.063 |
| Change on outward trip | Last voiced frame | 0.594 | 0.016 | 0.359 | 0.969 |
| Change on return trip | Last voiced frame | 0.625 | 0.016 | 0.312 | 0.953 |

During the overlapping count question, the controller requested silence
79 ms after the early address cue and 1.079 s after input began. This
measures the software request. The Stop row starts at recognition because
it arrived before an end-of-speech event. Its 63 ms excludes the time
spent hearing and recognising the word.

| Route change | Wheel speed at braking (rad/s) | Voice end to brake (s) | Voice end to confirmed rest (s) | Brake to rest in simulation (s) |
| --- | ---: | ---: | ---: | ---: |
| Outward | 3.916 | 0.594 | 1.032 | 0.096 |
| Return | 4.606 | 0.641 | 1.047 | 0.096 |

Rest required three consecutive wheel readings at or below 0.05 rad/s.
The new plan remained stationary until confirmation. Declining the new
destination and then asking to resume did not restart the abandoned route.

### Revising a trip

In the same run, the operator's synthetic request allowed the robot to
visit three stops in any order. It visited the back of the room, the board
and the screen, then returned within 2.10 cm of the start. In a second
trip the operator replaced the bookshelf with the board while the robot
was moving. The robot kept the door and the return leg. Its final position
was 2.73 cm from the original departure point.

With a temporary obstruction, the robot visited the board first and went
to the screen after the path reopened. When a fixed-order trip was blocked,
an instruction to insert the door before the screen preserved the nod at
the board and the wave at the screen in the proposed plan. A missing map
stopped the trip. Restoring the map did not restart motion.

The relative-landmark check required a clarification. The recogniser could
not distinguish “nod” from “not”. The robot stayed still and requested the
whole instruction again. With “nod your head” in a fresh utterance, it
selected the chair nearest the bookshelf, waved, visited the desk nearest
the board, nodded and returned within 2.26 cm. This counts as a completed
trip after clarification. The first attempt remains recorded.

### Switching topics

After reading “Gravitation” from the screen, the robot explained the
topic. A subsequent cancellation freed the local generation worker in
65 ms. Six typed questions then tested the transition from the blue sky
to sunset and rainbows. The robot simplified its explanation on request,
kept the sunset topic for a second example and changed to rainbows when
asked directly. It identified rainbows in the final recap. The median
time to a speech request was 2.464 s (range 2.118–3.722 s). These times
exclude speech recognition and speaker startup. The check uses topic
words and verifies that no new travel begins. It does not grade the
scientific quality of the answers.

### Observations and return accuracy

The screen reader identified “Gravitation” and, in a separate test copy
with a different slide, “Circular orbits”. The voice interruption test
replaced the route, read the slide, returned to the departure point and
explained the topic there. A second ordering explained it at the screen
before returning. In the follow-up lesson, the initial example involved
a ball. After returning the robot gave a fresh example of an apple
falling from a tree.

The five object inspections below used the local Qwen2.5-VL 3B model.
The clock runs from submitting the camera frame to the controller
receiving the result. It excludes travel and spoken delivery.

| Check | Object | Frame to result (s) | Observation reported |
| --- | --- | ---: | --- |
| Round trip | Bookshelf | 34.438 | Lettering unverified |
| Memory, first visit | Bookshelf | 6.547 | Lettering unverified |
| Memory, second visit | Screen | 11.578 | Gravitation formula |
| Board | Teaching board | 8.484 | Circular orbits formula |
| Desk | Teacher's desk | 10.156 | Lettering unverified |

The robot recalled the shelf and screen reports separately. These
checks establish that it preserved each observation and returned to
the right place. A model description can still be wrong. The two shelf
visits show how much processing time can vary for the same target.
These delays should be reported separately from dialogue time.

Across 13 measured returns, position error ranged from 2.10 to 2.75 cm
with a median of 2.50 cm. Five of those returns also recorded heading.
The largest absolute heading error was 2.523 degrees.

### Panel and articulation

The robot greeted the room six times with the instrument panel off, on,
on, off, off and on. The table gives the median per setting for the full
trial and for the first observed change in each channel after the greeting
started. CPU time includes the local telemetry client.

| Panel | Wall time (s) | Process CPU (ms) | Display onset (ms) | Arm onset (ms) | Gaze onset (ms) | Speech onset (ms) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Closed | 3.8235 | 109.38 | 0.6 | 60.3 | 197.5 | 26.7 |
| Open | 3.9606 | 156.25 | 0.5 | 92.3 | 214.7 | 60.3 |

All four channels appeared in each greeting. Across the six repetitions
the gap from the first to the last observed signal ranged from 186.1 to
220.4 ms. The median trial with the panel open took 0.137 s longer and
used 46.87 ms more CPU time. Three greetings per setting give a local
comparison only. The panel measures gaze in addition to the display,
speaker and arm signals used by the laboratory.

## Classroom diagnostics before the final run

In the first campaign (`be733ac`), 17 of 19 checks passed. A request for
the nearest empty seat reached a distance selector before the controller
considered occupancy. The room map cannot identify an empty seat. The
controller now checks this restriction before comparing distances or
building an itinerary. A separate relative-landmark trip had no completion
marker. Its cause could not be established. The repeated check uses one
recogniser across the two utterances and verifies that the robot stays
still during clarification.

The second campaign (`519ecf2`) also recorded 17 of 19. The latency run
saved its six measurements but lost the last console lines on Webots exit.
A separate inspection lost the local model service. Both count as failures.
The controller now writes its own log, and a pass requires one exact
completion marker and a successful Webots exit. Repeating another check
cannot replace the missing evidence in either earlier campaign.

The first gravity question took 7.250 s with preload disabled in the
original harness. A separate controller preload test took 2.422 s. A
subsequent cold start under memory pressure hit the old 12 s loader
timeout, discarded the partial load and took about 25 s to answer. The
launcher now requests weights alongside Webots and gives the background
loader up to 60 s. This deadline applies only to the load request.
The voice test starts without waiting for the language model and records
the preloader exit code. These individual observations span different
machine loads and cannot establish an average speed-up.

The third campaign (`b5a54da`) passed 18 of 19 checks. The local tutor
shifted from scattering at sunset to a rainbow when asked for another
example. It then failed to answer a direct question about rainbows.
The controller now separates a new self-contained question from a
context-dependent follow-up. The dialogue check also rejects a topic
change during that request for another example. Independent questions
do not erase the stored slide title or the saved return pose.

## Earlier accelerated laboratory run

This section records `c8cb1da`. The preceding accelerated check at
`e84970e` also passed all 144 functional trials.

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

## Earlier classroom measurements

### How classroom response times were measured

`interaction.started` opens one event with an `interaction_id`.

`interaction_channel.dispatched` is the controller command time for gaze, face, arm, speech or movement. `interaction_channel.onset` is recorded only after a measured signal: a change in expression, gaze or speech state written to the display, joint-sensor delta above 0.035 rad, Webots speaker playback, or wheel speed above 0.05 rad/s. Each onset stores simulation latency and wall latency from dispatch.

`interaction.completed` reports the first response and the channel spread, relative to the interaction start, with separate simulation and wall clocks. Spread uses absolute onset timestamps and is undefined for fewer than two channels or any missing onset. Channel delays still use each dispatch as their origin. A completed log entry closes the observation window and includes its reason, even on interruption. The simulator flags describe output coordination only. The D1 input-to-response and dispatch metrics retain their original definitions.

### First classroom checks with a moved chair

In a separate copy of the Webots world we moved CHAIR_1L_1 from (0.076, −2.159) to (−1.30, −0.39) metres. The instrument panel measured 2.24 m. TULPAR rounded this to 2.2 m in speech, identified the centre aisle and recalled the prior desk. The first wide-angle OCR attempt misread the title. A second run using camera zoom read “Gravitation” and restored the original field of view. An explanation followed a separate question.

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

### Changing a destination by voice, 22 December 2026

At the time of this test the controller closed superseded interactions, gave explicit head commands
priority over speech glances, and reported missing channels separately from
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

The latency and inspection checks below used `c8cb1da`. The paired
panel measurements used `ed110e4`. The runs predate the complete
classroom campaign and are reported separately.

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

### Earlier panel measurements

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
Use a dedicated Ollama instance so cold trials can unload the selected
model. Launch the classroom and the laboratory separately and allow
each to finish before starting the next one. The historical accelerated
control used `--mode=fast`. Use `--mode=realtime` for D1 timing.

```powershell
python -B -m unittest discover -s tests -q
python -B tools/voice_gate_checks.py
python -B tools/noise_checks.py
python -B tools/classroom_checks.py all
.\RUN-D1-CHECKS.cmd full
```

After the campaign finishes, use the [classroom exporter](aktobe.md#review-a-classroom-campaign)
with its printed directory. A separate [D1 export](d1-evaluation.md#build-a-reviewable-report)
recomputes the laboratory measurements from raw events. Keep the same
revision for the entire campaign and run one simulation at a time. Both
HTML reports work offline. Each can be copied on its own. The D1 CSV
and classroom JSON contain the numerical results for further analysis.

These scripted checks do not open the physical microphone. The acoustic
diagnostic above was run separately using a temporary test harness.
The listed commands use synthetic input. No recordings or live transcripts
are needed. The checks cover one machine and one synthetic speaker. They
cannot establish accuracy across human speakers, accents or microphones.
