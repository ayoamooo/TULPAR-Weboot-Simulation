# TULPAR interactive robot in Webots

[Запуск и управление по-русски](docs/quick-start-ru.md) · [Webots results](docs/webots-validation.md) · [Offline review](docs/integrated-review.md)

## Interactive classroom

**[START-AKTOBE.cmd](START-AKTOBE.cmd)** opens the interactive [Heriot-Watt Aktobe classroom](docs/aktobe.md).
Speak in English or press **K** inside the 3D view to type. Try “Where is the red bookshelf?”
followed by “Go there and wave”, or “Go to the second desk by the window and nod”.
The controller uses a live furniture map, lidar and sonar. Say “Hold on” and “Resume”
to suspend and continue a task. **S** cancels it. Press **C** for cameras, **V** for
voice feedback and **T** for tabletop placement. See the [design sources](docs/classroom-references.md).
Press **J** for the live, read-only instruments. Ask “What are we studying today?”,
confirm the proposed trip and ask “Can you explain that?” after TULPAR reads the slide.
Move a chair in Webots, wait a second and ask “What changed in the room?”.
Try “Visit the board and nod, then the screen and wave, then come back.”
Confirm the trip. While travelling, say “Add the door before the screen”.
TULPAR brakes, reads back the revised route and asks you to confirm again.
Use “in any order” for [flexible visits and detours](docs/aktobe.md#trips-with-several-stops).
The [development plan](docs/embodied-plan.md) links each feature to D1.
The [offline review](docs/integrated-review.md) pairs actual requests with
route proposals, compares live and replayed camera readings and links each
robot still to the corresponding motor targets and encoder readings.
For the unchanged lab experiment use [RUN-D1-CHECKS.cmd](RUN-D1-CHECKS.cmd)
with the [evaluation guide](docs/d1-evaluation.md). The optional
[showcase](docs/showcase.md) plays a scripted demonstration.

## Original laboratory

Open **START-TULPAR.cmd** on Windows for live English speech. The default world is
[worlds/tulpar_demo.wbt](worlds/tulpar_demo.wbt). Follow the [voice setup](docs/voice-setup.md)
for Vosk, WebRTC VAD, Webots R2025a and a local Ollama or llama.cpp server.

Try asking `What can you see?` or `Where are you going?`. The controller reads
camera recognition and navigation state directly. Say `Go to the marker` and wait for the
clarification question. Reply `The purple one` within 15 simulated seconds. A short
destination answer is valid for one turn only. Stop clears the pending question.
The overlay shows the active destination and registered objects in view.

The interactive world opens on a three-quarter portrait of TULPAR. Press `C` for
a wider view of the room and `V` to hide or restore the interface. The visor
shows nine expressions. The eyes lead the head when it turns and follow the
destination when the camera has a fresh recognition. The mouth moves during
Webots speech playback without analysing audio amplitude or phoneme timing.

The chest ring shows the current controller state. Red means the emergency stop
is latched. Green indicates navigation or search, amber indicates a pending
dialogue response, violet indicates speech playback and cyan is the idle colour.
The ring gives priority to the emergency stop and navigation while the robot talks.

To change the robot's appearance, edit the material palette and profiles in
[`tools/build_shells.py`](tools/build_shells.py), then run `python tools/build_shells.py`.
The generated visual parts are checked in. The physical links, sensors,
status light and display remain in [`TULPAR.proto`](protos/TULPAR.proto).

The head has a yaw joint and a pitch joint. The camera and display travel
with it. Each hand can rotate at the wrist independently of its shoulder.
Try the following spoken commands while stationary in either mode.

- `Look left`, `look right`, `look up`, `look down` or `look forward` holds a view for 3.5 simulated seconds.
- `Nod your head` or `shake your head` moves the head without driving the tracks.
- `Wave hello` lifts the right arm and rolls the wrist. Say `Wave with your left hand` to switch sides.
- `Show me a sad face` lowers the head and arms. `Look surprised` lifts them.

A search or approach takes priority over head commands. The head centres
during search and follows the bearing of a recently recognised destination
during approach. The front range sensor stays aligned with the chassis.
Emergency stop holds the six expressive joints at their measured angles.

For the D1 test protocol, use [the synthetic evaluation guide](docs/d1-evaluation.md).
See the [measured results](docs/webots-validation.md) and
[paired speech checks](docs/speech-robustness.md#paired-classroom-speech-checks).
The optional [legacy walkthrough](docs/showcase.md) has a separate launcher and world.

The first scene represents a controlled university demonstration room. It includes a floor route, carpet test area, tabletop support, operator figure, two marked targets, and a 0.6 m tracked robot based on the assembly concept.

### Laboratory behaviour

- The operator speaks naturally; local speech recognition transcribes each utterance, the deterministic command layer handles safety and named-object movement, and a local model answers open conversation with a facial emotion. A wake word is optional. Direct voice commands, including Stop, are handled immediately without the dialogue model.
- Floor mode: requests such as `come to me`, `move to the purple marker`, `drive to the bench`, or `approach the potted plant` control the simulated tracked base. TULPAR can navigate only to the two markers, the bench, or the potted plant, which are registered and recognised scene objects.
- Tabletop mode: the tracks remain locked; speech, animated face expressions, and arm gestures remain available.
- Spoken phrases can also request a greeting wave or a supported expression. `switch to floor mode` and `switch to tabletop mode` reposition the simulated robot between its two placements.
- `stop` or `emergency stop` bypasses the language model and cancels pending dialogue. The emergency stop remains latched until the operator says `clear emergency stop`.
- The controller records command, mode, outcome, response timing, and channel-start timestamps in `logs/tulpar-events.jsonl`.
- The Webots console shows compact event lines with allowed decision details such as target, mode, and rejection reason. It does not print spoken transcripts or generated reply text.

The controller supports keyboard development controls and a local voice path. It uses `TULPAR_VOSK_MODEL` when set; otherwise it automatically looks for the project-local English model under `voice-models/vosk-model-small-en-us-0.15`. Stop is checked on Vosk partial results for low-latency cancellation; safety commands, mode changes, greetings and direct emotion requests are handled through `core/command_policy.py`. Clear requests to move to a named scene object are resolved locally before dialogue generation, so the model cannot mislabel or delay the requested target. Other speech is sent to a local dialogue model asynchronously; Webots' Speaker reads its short response aloud and the face and arms use its validated emotion. The selected backend can be Ollama or the llama.cpp OpenAI-compatible server. Copy `START-TULPAR.local.example.cmd` to `START-TULPAR.local.cmd` and edit it once to select the local dialogue backend and model; the launcher reads it automatically. Directly opening the demo world also discovers the project-local Vosk model.

Natural-language requests to approach a named scene object use a deterministic local parser. For example, ask it to “move to the yellow marker”, “drive to the bench”, or “approach the potted plant.” The parser resolves only registered targets (`target-A`, `target-B`, `scene-bench`, or `scene-plant`); the controller separately checks that the target is freshly visible in the robot camera, floor mode is active, and the emergency stop is clear. Navigation coordinates come from the corresponding Webots scene node, never from the language model. A vague request such as “go to that object” or an ambiguous request naming multiple objects does not trigger motion. Open conversation still uses the local model, which never sends wheel or actuator values. Any spoken `stop` is handled immediately outside the model and invalidates pending model answers. Conversation context is kept in memory only; transcripts and replies are not written to the event log.

### Laboratory controls

Open `worlds/tulpar_demo.wbt` in Webots and run the simulation in real-time mode. The scene needs Webots R2025a or a compatible later release.

Voice examples:

- `TULPAR, go to the yellow marker.`
- `Could you come to me?`
- `Tulpar, what can you do?`
- `Say hello.` / `Show me happy.`
- `Switch to tabletop mode.` / `Switch to floor mode.`
- `Stop.` / `Emergency stop.` / `Clear emergency stop.`

Keys (development and test controls):

- `1` — approach the operator.
- `2` — approach the marker indicated by the simulated pointing pose (test control only; voice navigation asks for a named marker).
- `3` / `4` — set the simulated operator fingertip pose towards marker A / B; then press `2` to test camera-based selection.
- `S` — stop.
- `G` — greeting wave.
- `H`, `A`, `D`, `P`, `Y`, `W`, `O`, `I`, `N` — happy, angry, sad, surprised, sleepy, wink, love, thinking, neutral.
- `T` — switch between floor and tabletop modes.
- `E` — simulated emergency stop.
- `F` — toggle an invalid-range-sensor fault for the retry/stop check.
- `C` — cycle portrait, side, overview, overhead and robot-follow cameras.
- `V` — show or hide the interface without affecting the microphone.
- `5` — start the next planned technical trial (requires the listed placement mode).
- `6` / `7` — record the active trial as pass / fail after checking its stated outcome.

The scene is a software simulation. Floor, carpet, and tabletop friction are separate provisional contact settings that need pilot tuning; they are not measured material properties. The simulation does not establish physical braking distance, power consumption, or hardware safety.

For Windows microphone setup, run `SETUP-TULPAR-VOICE.ps1` once from PowerShell; it installs the optional voice packages, downloads the compact Vosk model into the ignored `voice-models/` folder, and creates a local launcher configuration without overwriting an existing one. Then start `START-TULPAR.cmd`. For local dialogue model setup and troubleshooting, see [`docs/voice-setup.md`](docs/voice-setup.md). If no Vosk model is present, the controller disables microphone input and keeps keyboard controls available. If the local dialogue service is unavailable, ordinary conversation reports an unavailable model; `stop` remains independent of the language model.

Approach to the operator requires a fresh camera recognition of the operator. The simulation then uses the operator's Webots world pose for navigation; that pose is simulator ground truth rather than a vision-model estimate. Marker selection uses Webots recognition labels and the image-space alignment between simulated shoulder and fingertip markers. Keys `3` and `4` move the virtual fingertip to create repeatable test poses; this is a simulation input, not real-world pointing detection or a learned vision model. If the operator, gesture markers, or targets are not visible, or alignment is ambiguous, the controller rejects the command instead of choosing a fixed target.

## Legacy 40-trial recorder

`scenarios/technical-trials.csv` lists each of the 40 planned trials separately. Regenerate it with `python -m core.trial_protocol` after changing the allocation. It contains inputs only; results and timestamps must come from actual simulation runs. The 10 greeting trials are split evenly between tabletop and floor placement.

The controller writes completed outcomes to `logs/technical-trial-results.csv`. Start a trial with `5`; the robot is reset to the same floor or tabletop pose between trials. For stop trials, it begins approaching the operator so you can issue `stop` while the tracks are moving. Use `6` for pass or `7` for fail after observing the outcome. A pass is rejected until the scenario reaches its measured success condition. The CSV records the planned scenario and elapsed Webots simulation time; an unrun trial has no result row. Existing result rows are kept and the controller resumes at the first unrecorded trial ID.

For the full setup and per-trial procedure, see [`docs/simulation-runbook.md`](docs/simulation-runbook.md). Marking a trial as failed now cancels the current movement or wave before the result is saved.

The controller event log tags scenario events with the active trial ID. The marker-selection block alternates the expected target evenly between target A and target B; the trial prompt tells you which simulated pointing-pose key to use. After running trials, `python -m core.trial_analysis` prints counts, observed pass rates, target-selection accuracy, response-time summaries, and channel-start spreads from those files. Empty or unmeasured quantities stay unavailable; the analysis does not invent values. The greeting voice now starts with the face response, just before the first simulated arm movement.

![Webots preview of TULPAR greeting in tabletop mode](docs/assets/tulpar-walkthrough-preview.png)
