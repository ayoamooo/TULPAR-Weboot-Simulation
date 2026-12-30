# Heriot-Watt Aktobe classroom

Open [START-AKTOBE.cmd](../START-AKTOBE.cmd) in Windows, or load
[tulpar_aktobe.wbt](../worlds/tulpar_aktobe.wbt) in Webots R2025a.
The launcher uses the existing [local speech configuration](voice-setup.md).
Click inside the 3D view for keyboard input. The classroom starts in floor mode,
with no scripted actions and the text overlay hidden. A close three-quarter
view shows the robot at the home pad. Press **C** for the whole room. The
first drive from either of these two views switches to the follow camera.
The viewing angle never changes the image supplied to recognition.

| Request | Key | Behaviour |
| --- | --- | --- |
| Go to the screen | 8 | Approach the display on wheels |
| Go to the board | 9 | Approach the teaching board beside the windows |
| Go to the desk | 0 | Approach the teacher's desk |
| Stop | S | Stop the tracks |
| Emergency stop | E | Toggle the motion lock and discard unfinished work |
| Wave hello | G | Greet the operator |
| Switch to tabletop mode | T | Toggle between the desk and the starting point in the aisle |
| Change the external view | C | Cycle through the front, rear, overhead, follow and portrait views |
| Show voice feedback | V | Toggle speech, status and recognised targets |
| Open text console | K | Send an English request locally |
| Toggle instruments | J | Start a read-only browser view or shut down its local server |

## Exploring a lesson

Ask “What are we studying today?” and wait for the question before answering
“Yes please”. TULPAR approaches the screen, checks for a recent screen recognition,
zooms the simulated camera from 1.95 to 1.68 radians, captures a frame and restores
the field of view. Windows English OCR reads the heading. The optional panel reader
checks multiple views of the same image. If they disagree, the robot asks for
a clearer view. Where no panel was detected, the original heading reader can
retry an enlarged version of the same frame. Reading errors are still possible.

After a successful reading, try “Can you explain that?”. The local language model
receives the heading as data and produces an explanation. It cannot issue a movement
from this call. The first detected speech playback can trigger a nod. The offer to
explain expires after 25 simulated seconds. A direct follow-up can refer to the
reading for 120 simulated seconds. Stop cancels pending work and restores the camera.

Try a complete request while TULPAR is driving to the bookshelf.

> Forget about the bookshelf, read the slide and explain it after you come back.

Listen to the proposed order, then say “yes” or “no”. For the opposite order,
ask TULPAR to explain the slide **before returning**. The controller records
the departure position and heading on confirmation. It checks a new camera
frame on arrival. If it cannot read the heading it stops at the screen.
A pause preserves the point of departure. Explicitly withdrawing the current
destination clears the old task, even if you decline the replacement.
During an announcement, name the destination you are cancelling or address
TULPAR directly to distinguish the new request from speaker echo.

### Following a change of subject

After reading a slide, try “Why is the sky blue?” and “Can you say that more
simply?” Then ask “Why is it red at sunset?” and “How does a rainbow form?”
For a self-contained question the local model can start fresh, even when
the previous illustration mentioned the new subject. A pronoun, a comparison
or a request for simpler wording keeps the preceding exchange in scope.
For a new illustration the model first chooses a setting, then describes the
same phenomenon there. The robot keeps the slide title and return position
available separately. Questions about the room still use the
scene and camera paths. When an example reverses an explicit comparison such
as “more force” to “less force”, the controller retries once and can decline
to give that example. This check covers a few English word pairs. Generated
explanations can still contain factual errors.

### Conversation memory

Ask “What did I say about my astronomy project?” after mentioning it in an
ordinary conversation. TULPAR selects one exchange by matching topic words
in up to 20 recent exchanges held in memory. To return to an earlier subject
after a topic change, try “Going back to leaves, why do they change colour?”
An explicit topic selects a past exchange for a spoken reply only. It cannot
restart a movement. The search can miss synonyms. Requests
for a speaker’s words quote that speaker directly. For a recap of a discussion,
the local model receives the matched exchange through a speech-only request. Camera
readings and movement plans stay separate. Restarting clears the history.

## Spatial memory and instruments

Drag a chair partway into the aisle in Webots. Wait about one simulated second,
then ask “What moved?”, “Where was it before?” and “How far did it move?”.
TULPAR compares the mapped furniture coordinates with stable earlier positions.
It records a displacement of at least 12 cm once the object settles for 0.5 s.
The last 12 changes stay in memory for this session. The distance is the straight
line between positions. Rotations alone and objects outside the registry are not tracked.

The registered chairs can also be destinations. Try “Where is the nearest
chair?”, “Go to it and wave”, or “Face the chair that just moved”. A chair
keeps its identity during a pause, confirmation or replan. A reference to
a moved chair needs a stable observation. The map gives no evidence of
occupancy. If a chair is boxed in, TULPAR can stop without approaching it.
For a combined task, try “Go to the chair that just moved and explain what
today's lecture is about”. The proposed trip to the screen requires a yes.
The explanation uses only the recognised heading.

### Choosing furniture relative to a landmark

Ask “Which seat is closest to the door?” or “Which student desk is farthest
from the teacher's desk?” TULPAR reports the straight-line distance to the
landmark and to itself. It compares the current centres of registered furniture
with the selected map point. The door and windows each have one reference
point. If distances tie, the nearer item to TULPAR takes priority, followed by
the stable scene ID. Seat names refer to their original desk and aisle side
even when the seat has moved.

The map has no occupancy signal. For “Go to the nearest empty seat” the
robot explains this limit and waits for a new request. It cannot silently
drop “empty” and drive to the nearest chair. Asking about occupancy during
a trip leaves that trip active. An explicit replacement cancels it.

Try “Go to the chair closest to where the books are kept and wave.” The local
language model names the landmark when it is described by function. The map
selects the seat and checks the path. Listen to the proposed destination before
saying “yes”. A wrong interpretation can be declined with “no”. For a blocked
seat the robot can offer a reachable alternative. If the selected item changes
before confirmation, the robot asks again. Once driving, it follows the
confirmed item. During a trip to a desk, say “Actually, the one nearest the
board instead” to stop and confirm a different desk.

### Trips with several stops

If moving furniture closes the route, the robot stops and waits up to four
simulation seconds. This also applies to a single destination. Reopening
requires a stable map, clear range sensor and a fresh path. Cancelling while
waiting discards the route even if the obstruction later disappears.

Give up to four named stops and up to eight actions in total, plus an optional
return. Wait for the confirmation question to finish before saying “yes”.

* “Go to the bookshelf, wave, then the door and nod, and come back.”
  This keeps the spoken order. The return pose is measured at confirmation.
* “Visit the board, the back of the room and the screen in any order and come
  back.” TULPAR compares the lengths of grid routes to the parking points,
  including the final trip back. It recalculates the remaining order before
  each leg. The estimate excludes pivot time and the final heading adjustment.
* “Visit the door and the screen in any order and nod at each stop.”
  A gesture stays with its destination when the trip is reordered.
* “Go to the chair closest to where the books are kept and wave, then the
  desk closest to the board and nod, then come back.” The model identifies
  the bookshelf. The controller selects the chair and desk from the same
  map snapshot and asks before starting the trip.
* “Visit the student desk nearest the door, then the chair closest to it.”
  Here “it” means the desk chosen in the first step.

Ask “What's next?” to hear the pending steps. “Skip this stop” drops the
current visit and its remaining gestures. “Pause” and “Resume” preserve the
return pose. “Cancel the trip” discards the whole task.

To change a single visit, name the stop while the trip is awaiting
confirmation, underway or paused. For example, try the following exchange.

1. “Visit the door and wave, then the bookshelf and nod, then come back.”
2. Say “Yes” and wait until the robot starts moving.
3. “Please replace the bookshelf with the board.”
4. Listen to the revised plan and say “Yes”. The robot still waves at the
   door, nods at the board and returns to the original departure point.

“Skip the bookshelf” removes that visit and its gestures. The robot pauses
and asks before executing a revised itinerary. The shorter “Skip this stop”
continues straight to the next authorised visit. A named edit applies to one
unique remaining stop. If the name occurs twice or the new object is unknown,
TULPAR asks for clarification. Completed visits stay completed.

To insert a visit, say “Add the door before the screen” or “Include the
bookshelf after the board”. TULPAR stops, reads back the remaining visits
in that order and waits for confirmation. The revised order replaces any
earlier choice of “in any order”. Gestures stay with the original visits.
The new visit has no gesture. A fifth destination, a duplicate or an edit
that would change what “it” refers to requires a new route description.

If the path changes, the driver first looks for a detour. On a flexible
trip it can defer a blocked destination and retry it after another arrival.
If moving furniture cuts off an active visit and no other authorised leg
is available, TULPAR brakes and waits up to four simulation seconds.
Two matching map samples, a fresh route and a clear range reading are
required to continue. The panel shows **Waiting for clearance**. During
this interval you can pause, stop or change the trip. A new assignment
supersedes the wait. A persistent blockage or sensor failure ends the trip.

**Map unavailable** means at least one registered pose cannot be verified.
The driver requires a complete set of 28 upright furniture poses. A missing
or invalid reading cancels travel, including any clearance wait. The panel
can still show the last known layout. Once a complete map returns, give
a new instruction. A recovered sensor cannot restart a cancelled trip.

If the closest chair is inaccessible, listen for the alternative in the
confirmation question. TULPAR checks the choices again when you say “yes”.
A changed selection needs a new confirmation. After departure, each visit
keeps the same object identity, including after a pause. The flexible planner
scores the path to each chair's accessible approach from the previous stop.
Use a separate request for camera inspection.

### Instruments

Press **J** inside Webots to open the instruments in the default browser.
Drag the map to rotate it, select **Plan** for a top view and toggle **Lidar**
to separate registered geometry from current range samples. The orange line marks
the latest displacement. Joint angles are sensor readings. The map uses box
envelopes and schematic heights. A pale beam endpoint is a lidar measurement.
The sonar saturates at 1.5 m. The route length follows the current waypoints.
The panel also shows a live articulated twin driven by those six measurements and
an interaction timing card with dispatch and measured onset latencies.

The controller serves an unguessable, session-specific path on 127.0.0.1.
The page receives a downsampled virtual camera feed, numerical readings and
fixed labels, never audio, utterances or OCR output. It cannot send commands.
Updates are capped at 8 Hz for instruments and approximately 3 Hz for frames.
The last sample remains visible if the simulation pauses. Closing a browser tab
does not stop the feed. Press **J** again in Webots to stop it or exit Webots.
The separate D1 lab never starts this server.

## Conversation and control

Press **K** to open the optional text window (Python with Tk support). Enter sends a
request through the same dispatcher as recognised speech. Escape stops the task
in the text window. The microphone remains available. Keep Webots running while typing.

## Expressive interaction

Each response groups its gaze shift, face frame, arm pose and spoken reply in one
interaction event. The event log separates the controller command from the measured
onset: a rendered display frame, joint-sensor movement, Webots speaker playback and
wheel-sensor motion. Wall time and simulation time are recorded separately, and each
completed interaction reports the first onset and the spread across channels next
to the D1 references of 2 s and 0.25 s. A short listening glance alternates side
between replies. Spontaneous nods start only when Webots reports speech playback,
and are suppressed while driving or inspecting.

Uncertain requests and failed tasks use a recovery cue: a bounded face and arm pose,
a short spoken explanation, an optional head shake, then a return to neutral. Stop
remains independent of all of this: it restores the camera zoom, stops speech,
discards waiting model requests and returns the joints to a locked neutral path.
Joint velocities stay below the motor limits in `TULPAR.proto`.

Try these as separate turns. Each movement starts from the current pose.

| English request | Expected behaviour |
| --- | --- |
| Where is the red bookshelf? | Report direction relative to the chassis and straight-line distance on the map. |
| Go there and wave | Navigate to the object just discussed, then wave. |
| Go to a table | Ask for a row and side. Try "The second one", then "Window side". |
| Go to the opposite desk and nod | Use the previous desk to resolve the opposite side. |
| Take me to where the slides are shown and wave | The local model can propose the screen. Confirm the spoken plan with "yes" or decline with "no". |
| Hold on | Halt the current task and retain its remaining steps. |
| Resume | Plan again from the current position and continue. |
| Stop | Clear pending motion, confirmation and suspended work. Use emergency stop to latch the lock. |
| Go to the screen and tell me what is on it | Approach, face the screen and inspect a new camera frame. |

Use English. "Hold on" is preferable to a single short "Pause" with the small Vosk
model. Wait for the robot to finish speaking before replying. Stop and emergency stop
are prioritised during playback. Confirmation and clarification usually expire
after 20 seconds of simulation time. Long tour prompts get at least the
estimated speaking time plus eight seconds. Avoid fast-forward when speaking.

## Free speech in the classroom

Speak in English or press K to type. You can describe the purpose of a place,
combine a trip with a gesture or ask a follow-up question. For example, try
“Can you park by the spot where they keep the books and give me a wave?”
Listen to the proposed destination and action before saying “yes” or “no”.
Ask “Where is the screen?” and follow up with “Would you mind turning to face it?”
The controller binds the reference to the object under discussion. Questions
about location or furniture counts can use the current room map without driving.

The local language model (by default Qwen3 4B via Ollama) receives a complete
request, recent conversation and scene state. It can propose up to five skills.
For a proposed task it generates just the steps. For a conversational turn it
generates a spoken answer and expression. Position and quantity questions are
answered from the room state at execution time.
The controller checks the proposal, resolves map IDs and requests confirmation
before executing inferred actions. To check an indirect destination, a separate
classification sees the user's description without the model's proposed ID.
A disagreement triggers clarification. Navigation, obstacle checks and safety
locks stay in the controller. A language model cannot add new motor skills.

On Windows, `START-AKTOBE.cmd` asks the local Ollama service to load the
dialogue weights while Webots opens the room. This optional step uses
`pythonw.exe` and sends no prompt, audio or camera frame. Opening the world
directly starts a background loader in the controller instead. The first
question can arrive while the weights are loading. Neither the motion loop
nor the Stop recogniser waits for the dialogue model. The D1 lab controls
its own warm and cold conditions.

Aktobe opens the voice activity gate after 160 ms of detected speech inside
a 320 ms window. This is more sensitive to short or quiet turns. The D1 world
keeps its original gate. If a turn is unclear, the idle robot can ask for a
repeat. If one decoder hears “nod” and the first pass heard “not”, repeat the
whole instruction with “nod your head” if you meant the gesture. No plan
is queued from the conflicting turn. During a trip, an unresolved full address such as “Hey robot, …”
pauses the task and preserves the remaining stops for explicit resume.
An unresolved address also clears an unconfirmed offer, so a later “yes”
cannot launch the old route. Unaddressed noise does neither. A partial
wake word during playback may quiet the speaker but cannot change a route.

Vosk handles stops during speech and short, confident commands at the end
of a turn. A single uninterrupted segment with confidence of at least 0.95
on every word can enter the same semantic planner immediately. When the
quietest tenth of non-silent frames has relatively high power, an indirect
request that the parser cannot resolve gets a second opinion. If the two
decoders agree except for the final word of such a request and neither
version is understood, TULPAR asks for a rephrase. Multiple
segments or uncertain words go to Whisper Small on a background CPU thread,
when available. A confidence score is an estimate and can be wrong. Aktobe closes the turn after approximately 580 ms of silence. Speech longer than 20 seconds
is discarded. A new turn or stop invalidates outstanding recognition.
The second transcript can help with a misheard word. Audio stays in memory.
During warm-up or if Whisper is unavailable, Vosk can still recognise speech.
With no language model, only requests understood by the local parser work.

When another turn supersedes a pending answer, Webots signals the worker to
close that turn's loopback connection. The worker checks for cancellation
while waiting for headers and while reading the body, at intervals of up
to 50 ms while idle. A second check prevents late replies entering speech,
history or the motion queue. This does not guarantee when the model server
will release its own compute resources.

The `conversation` check interrupts a question after the HTTP request is
sent. It measures when the controller worker becomes available again and
checks that the abandoned question stays out of subsequent context.
Question-to-dispatch durations in that check use typed input. For synthetic
speech onset measurements use the separate `latency` check.

After the operator accepts an explanation of the slide, the local tutor
produces a definition and an example in one request. For a new example
after a two-sentence introduction, it receives the principle and the
previous illustration separately. It selects an object and explains the
effect on that object. Only the answer reaches the speaker. This turn
cannot request travel. A copied sentence, a repeated object name or a
reversed comparison can trigger one retry. These checks cannot establish
factual accuracy.

### Follow-up explanations

Try “I'm struggling with today's lecture. Could you help me?” Confirm the
proposed screen visit. After TULPAR reads the heading, accept its offer of
an explanation and ask for a simpler version using your own words. The
speech model receives the latest question, the title and its previous answer.
The motion planner sees only whether a reading is available. It cannot see
the OCR text or execute instructions embedded in a slide. The title gives
the subject, so explanations use general knowledge of that subject.

For two minutes of simulation time after reading, the robot can propose a
return to the pose measured when the screen trip was confirmed. For example,
try “Actually, explain it more simply and come back here.” Confirm only if the
spoken plan matches what you want. You can ask for the return first with
“Come back to me and give me an everyday example.” The controller preserves
the order of the two requests, including when joined by “before” or “after”.
It asks for clarification when the sequence is ambiguous. A new turn or a
failed explanation cancels a return that is still waiting to start.

### Interrupting a reply

Say “Stop” to halt the current action. To interrupt with a new request while
TULPAR is speaking, start the request with “Tulpar” or “Hey robot” and use a complete phrase,
for example “Hey robot, how many chairs are in this room?” The controller compares
recognised words against its outgoing speech and stops playback for a new
addressed turn. Say confirmations after the robot finishes asking. The regular
echo guard still applies to unaddressed speech. During an active task, an
explicit correction such as “Actually, go to the bookshelf instead” can also
interrupt without a wake word. A correction such as “Hey
robot, go to the door instead of the bookshelf” brakes the old route before
offering the new one for confirmation. Declining the offer discards the trip.

During playback, an early name cue from Vosk can silence TULPAR before
the question ends. This lets the detector hear the silence at the end of
the new turn. A partial cue cannot drive the robot, approve a trip, release
a lock or bypass the echo guard. Mentioning a robot in background speech
can also cause a pause. For a reliable interruption, start with “Hey robot”
and ask a complete question. Stop remains independent of the name cue.

The `voice_latency` event records time from the last frame with detected voice
to the Webots Speaker playback signal. It reports endpoint wait, recognition,
planning plus dispatch and speaker startup separately. For a stop recognised
before the end of the turn, the anchor is recognition. The estimate depends on
voice activity detection and Webots sampling. Event records contain timings
and decoder names. Audio and recognised words stay in memory.

Complete read-only count questions can use the first decoder if the whole
utterance matches and passes its confidence check. A request with a second
action still uses the ordinary recognition and planning pipeline.

### Optional local speech setup

Use the same Python installation as Webots. Install the existing voice
dependencies first, then run `python -m pip install -e ".[free-speech]"`
or `python -m pip install --target voice-models/whisper-runtime faster-whisper==1.2.1`.
Place a complete CTranslate2 copy of `Systran/faster-whisper-small` in
`voice-models/whisper-small` or point `TULPAR_WHISPER_MODEL` to its directory.
The default Hugging Face cache is also checked. The directory must include
`model.bin`, `config.json`, `tokenizer.json` and `vocabulary.txt`.
The controller never downloads weights. Set `TULPAR_ASR=vosk` before launch
to disable the second pass. The original lab world keeps its existing decoder.

For short English turns you can also run `python -m tools.install_short_voice`
once while connected. This verifies a pinned copy of
[Whisper Base English](https://huggingface.co/Systran/faster-whisper-base.en/tree/3d3d5dee26484f91867d81cb899cfcf72b96be6c)
in `voice-models/whisper-base.en`. When both models are available, the
interactive recogniser uses Base for uncertain audio of at most three seconds
and six first-pass words, plus furniture counts up to six seconds with a
longer preamble. Small handles the remaining speech. An explicit
`TULPAR_WHISPER_MODEL` disables automatic selection. All recognition runs
locally. The online installer is separate from startup.

A stable noise floor over 500 ms enables a light spectral filter if NumPy
is installed. The independent stop recogniser still receives the original
audio. After a complete room count, the system can shorten the usual 580 ms
of silence to 400 ms. The final transcript must still qualify as a read-only
query. It cannot confirm travel or trigger a gesture. A new turn invalidates
pending results from older audio.

In steady noise, a short unfamiliar word can sound like a gesture. If
the restricted recogniser suggests a similar gesture and the main
recogniser has no matching command, an idle TULPAR can ask you to repeat
the request. The alternative can never trigger a gesture. Try a whole
clause such as “Could you wave your left hand at me?” An unrelated turn
continues normally. Explicit Stop, pause and confirmation still have
their own handling.

Run `python -B -m tools.continuous_voice --out outputs/voice/stream.json`
with a new file name to measure recognition on a paced stream. The Windows
test synthesises 30 turns in memory at three speaking rates. Two blocks add
continuous seeded noise, including during the gaps. It records delivery,
word edits, intent agreement and time from the end of the synthesised clip.
It never opens a microphone or moves the robot. A negative time for Stop
means the decoder recognised it before the clip ended. The Webots latency
suite separately measures playback, changes of destination and braking.

Use `python -B -m tools.continuous_voice --rephrases --out outputs/voice/details.json`
for a separate series on complete gestures, refusal, withdrawal, pause and
Stop. Keep this series separate from the original 30 turns. A clarification
does not count as a correct first attempt.

For an [integrated review](integrated-review.md), add `--evidence` to
both commands. The recorder checks that the decoder and test driver
are clean before and after capture. It wraps each set of measurements
with a revision and a fingerprint of that set's stimuli. The ordinary
commands above retain the original JSON format.

When Vosk hears a distance qualifier and a room object together, Whisper
gets a short list of classroom nouns to help distinguish similar sounds.
The list contains no commands or confirmations. The controller still
checks for conflicting negation and asks before starting a tour.

### Reproducible checks

Run from the repository root with a local model server. Audio checks need
Windows SAPI, an English voice, pywin32, Vosk and local Whisper Small.
None of these checks opens the microphone.

| Command | Scope |
| --- | --- |
| `python -B tools/voice_gate_checks.py` | Compare onset detection at three speech rates, in quiet and with additive noise |
| `python -B tools/noise_checks.py` | Count gate activations, repeat requests and delivered transcripts on 40 one-second inputs without speech |
| `python -B tools/classroom_checks.py latency` | Paced synthetic PCM through recognition and real-time Webots playback, including task changes on the outward and return legs |
| `python -B tools/classroom_checks.py tour` | Spoken edits, flexible detours, a fixed stop reopening, an insertion during a blockage, missing map data, noisy relative seats, interruption, resume and return error |
| `python -B tools/classroom_checks.py relative` | Synthetic speech and confirmation for a mixed chair and desk trip, then a typed replacement during landmark inference with flexible order and a gesture at each stop |
| `python -B tools/dialogue_timing.py` | Warm local planning times on 12 fixed texts, without audio or Webots |
| `python -B tools/classroom_checks.py conversation` | Read a slide, change topic and check six typed questions, including a recap. Reports wall time to dispatch and checks topic words and absence of motion, without grading scientific accuracy. |
| `python -B tools/classroom_checks.py lesson` | Typed dialogue with local inference, screen capture, a simpler explanation and a measured trip back |
| `python -B tools/classroom_checks.py lesson_reverse` | Typed dialogue with the trip back before the next example |
| `python -B tools/free_speech_checks.py` | Text planning in a minimal floor-mode context |
| `python -B tools/free_speech_checks.py --audio` | Synthetic voice through recognition and planning |
| `python -B tools/free_speech_checks.py --tours` | Compare 12 synthetic requests with expected multi-stop actions, order, gestures and landmark relations |
| `python -B tools/free_speech_checks.py --tours --snr 12` | Repeat the same requests with seeded additive Gaussian noise at 12 dB SNR |
| `python -B tools/free_speech_checks.py --asr-only --snr 12` | Word errors with reproducible additive noise at 12 dB SNR |
| `python -B tools/classroom_checks.py trip` | Replace an active route, read the slide, return and explain |
| `python -B tools/classroom_checks.py trip_reverse` | Replace an active route, explain at the screen and then return |
| `python -B tools/classroom_checks.py trip_voice` | In-memory synthetic speech through local recognition during a route announcement, with a spoken confirmation and camera check |
| `python -B tools/classroom_checks.py spatial` | Synthetic speech and confirmation for a relative seat request, arrival and gesture, then typed distance, route replacement and missing landmark checks |
| `python -B tools/classroom_checks.py free` | Isolated Webots controller, synthetic trip, confirmation, gesture and typed follow-up |

In single warm runs on the development laptop with Qwen3 4B, the median
request-to-plan time across 12 prompts was 3.268 s at revision 2cf39c9 and
1.445 s with compact action output. The longest request in those runs went
from 11.490 s to 2.658 s. Both runs matched all 12 expected skill lists.
Timing varies with model residency and machine load. This measurement
excludes voice capture, decoding, playback and robot movement.

An earlier planning check with Microsoft Zira, Qwen3 4B and Whisper Small
produced the expected skills for 12 requests and no actions for six
controls. It did not grade the spoken answers. Recognition cost and errors
now have a separate [paired comparison](speech-robustness.md#results-with-a-persistent-decoder).
It keeps the decoder loaded across clips, as in an interactive session.
Use the paced Webots check for the delay until speech playback. The tour
check also injects an unclear interruption at the controller boundary to
test explicit resume independently of audio recognition.

## Reading the screen

Install the extra with `python -m pip install -e ".[vision]"` on a Windows PC with
English OCR. The reader finds a centred quadrilateral, corrects perspective and
passes up to six images to a single local process. A pair of matching readings
can supply text. Conflicting labels and blank frames lead to an explicit
uncertainty response. A Stop or a new turn cancels the native reader. The robot
never interprets words printed on a slide as an instruction.

For offline verification, set `QA_CAMERA=1` for a synthetic classroom campaign
including slide, alternate, memory, board, desk and roundtrip. Then run
`python -B -m tools.vision_replay .tmp/classroom-ID --out outputs/vision/reading.json`.
The probe checks seven saved views, a new title, a blank and a degraded image,
then reports the time to stop a running OCR process. Expected words belong
exclusively to the test. Ordinary classroom use keeps image pixels in memory.

## Inspecting an object and returning

Try “Go to the bookshelf and look at it, then come back and tell me what you saw.”
Wait for the proposed route and answer “Yes”. TULPAR saves its current GPS
position and heading at confirmation. The bookshelf, teacher’s desk, screen and
board have distinct recognition labels in this world. Other destinations are
available for navigation but lack that independent check for an inspection.

The controller waits for a recent target recognition after aiming, then inspects
the target crop. Where a label is readable, it reports the text and may describe
a visible circle, panel colour or bands of colour. Other views can be described
by the local vision model. These descriptions can be wrong. A missing target, failed
model request or blocked path stops the task. The return leg uses the current
map and live obstacle checks. A short straight approach helps the tracks settle
in the original orientation. “Hold on” and “Resume” preserve the departure pose
and any completed observation. “Stop” discards the unfinished trip.

With the optional panel reader installed, the robot loads the vision model
only when it needs a caption. Otherwise it starts loading the model during a
confirmed approach. Loading uses no camera or speech data. The controller
measures the wait for an observation separately from driving and speech.

After two visits, try these questions.

- “What did you see at the bookshelf?” retrieves the latest visit to that object.
- “Go there and look at it then come back” proposes another visit to the object
  you just recalled. Confirm or decline the named destination before motion.
- “Compare the screen and the bookshelf” reads both descriptions in that order.
- “What did you see there?” retrieves the most recently completed inspection.
- “What can you see?” uses current recognition labels.

Each object retains one caption, its location and timestamps in memory for
three simulated minutes after the report. A repeat visit replaces that object’s
caption. Recall states the age of the frame and warns if the mapped object has
moved at least 12 cm. A caption may contain errors. The robot keeps it outside
the history used for planning and never treats its contents as commands.

Run `python -B tools/classroom_checks.py roundtrip` on Windows with local Qwen3,
Qwen2.5-VL and Vosk installed. The test uses synthetic speech in an isolated
copy of Webots with the microphone disabled. Substitute `board` or `desk` to
change the destination. The `memory` check visits the shelf and screen in
sequence and asks about each. During that check the simulation slows to at
most real time while waiting for the models so accelerated time does not expire
the first memory prematurely. Set `QA_CAMERA=1` to save virtual test frames.

## Navigation

The room has 17 named destinations. Rows 1 to 4 run from the screen towards
the back. Desks on the door side have L identifiers and those on the window
side have R identifiers. These names stay fixed when the robot turns.
The controller samples the simulated positions and orientations of 28 furniture
nodes, GPS and IMU. This is privileged simulator information. Camera recognition
provides the separate answer to "What can you see?".

A* uses a 10 cm grid and padded furniture footprints. During travel the controller
checks for changed furniture, projects unexpected lidar returns into temporary
obstacles and stops for near sonar returns. The route has a retry limit and a
progress timeout. A blocked destination may require a fresh request. A single
scan plane can miss objects above or below it. Tracks stay locked in tabletop mode.
The [lab](../worlds/tulpar_demo.wbt) retains its separate D1 trials and showcase.
See [design references](classroom-references.md) for technical sources.

## Visual basis

The [Zhubanov University newspaper, 29 February 2024, page 16](https://zhubanov.edu.kz/media/uploads/tkuanyshev/2025/10/27/01-02-2024.pdf#page=16)
shows Heriot-Watt classes in Aktobe. The audience photograph informed the
blue wall panels, suspended rounded lights, red telephone-box bookshelf,
black desk frames, lower shelves and white chairs. A second photograph informed
the oak backdrop, striped shades, display and rolling board. The gravity slide
and orbit diagram were drawn specifically for this scene.

The two views may show different rooms. The 9.4 × 7.3 m floor, 3.33 m ceiling,
door location, four rows of paired desks, 16 seats and aisle widths are estimates.
The scene is a composite for testing robot behaviour. It is unsuitable for
measuring the actual building.

## Rebuilding

All meshes, materials and physics geometry load locally. Run
`python tools/build_aktobe.py` to regenerate the world and its seven PROTOs.
It adds the luminous start pad, ceiling light slots, cove strips, display halo
and corner planters. Run `python tools/build_shells.py` to regenerate the TULPAR
shells, grilles, track guards and articulated grippers. The same command
updates the geometry profiles embedded in the instrument panel. Drag the
robot to rotate the pose view, or double-click it to reset the view.
For new textures, run `python tools/aktobe_materials.py` with NumPy and Pillow.
Fonts are resolved from the local Arial and Times families or DejaVu.
The classroom uses static collision geometry and the existing TULPAR model.

### Inspecting the robot

Run `python -B tools/classroom_checks.py robot` for the separate visual
and encoder check. It opens an isolated Webots world without a microphone.
The printed folder contains the launch view, side and rear views, poses
and the virtual camera frame in `renders/`. Its `motion.json` contains
measured joint angles, motor targets, the chassis speed command and the
playback flag at each step. These are diagnostic samples, not D1 trials.
The test also rejects model-loading errors from Webots.

The gaze controller follows a point up to 54 cm along the planned route
without removing any driving waypoint. Speech gestures alternate hands on
estimated accents. The mouth follows vowel groups during actual playback.
The estimates come from the outgoing words, not measured phoneme timings.
An emergency stop freezes articulation. Navigation folds the hands in and
the face returns to neutral after the active exchange.

## Verification

Run `python -m unittest discover -s tests -q` from the project root.

For end-to-end checks on Windows, install the local speech models and
start the local language and vision models as described above. Run
one command at a time from the project root. The first command covers all
19 classroom checks. The second focuses on changes during travel.

```powershell
python -B tools/classroom_checks.py all
python -B tools/classroom_checks.py tour relative trip_voice latency
```

Each multi-check run writes `plan.json` before starting Webots and updates
`summary.json` after each suite in its own `.tmp/classroom-…` folder.
The runner keeps earlier failures when a later check passes. It checks that
the revision, model configuration and copied inputs agree across the run.
The alternate slide changes only its isolated screen PROTO. A successful
second utterance after a request to repeat is marked as a clarification.
The relative trip still has to meet the same visit order and return tolerance.
The same recogniser processes the original audio and the fresh clarification.
The safety check requires the robot to stay still throughout the clarification.
The `latency` folder includes `latency.json`. A hush event marks the
controller's request to cut off its current voice. The input clock starts
when the synthetic feed is launched. The cue clock starts at the frame
that triggered early address detection. For two changes of destination,
the test independently checks the first zero track command after recognition
and three subsequent wheel readings at or below 0.05 rad/s. Wall-clock and
simulation intervals have separate fields. No text or audio enters this JSON.
These checks use synthetic speech, typed turns and selected simulated faults.
They do not start the separate D1 laboratory experiment.

Each `tools/classroom_checks.py` run prints its own directory under `.tmp`.
Before Webots starts, `manifest.json` records the suite, mode, source revision,
the configured model names and checksums of the copied test harness, world,
controller scripts, panel, Python modules, PROTOs, meshes, textures and
scenario tables. Compare `bundle_sha256` across repeats to spot differences
in the simulation inputs, including temporary overrides used in a test.
Model names alone do not verify the weights in use. The panel suite records
the condition order. The paced Ollama suite launches the same weight loader
as the interactive Windows shortcut. A successful preload exit is required,
but the test never waits for preload before feeding the first question.
The controller writes `checks.log` directly. The launcher saves Webots output
in `webots.log` because the last console lines can be lost during shutdown.
Check both files alongside `outcome.json`. A pass requires a zero Webots exit
code and exactly one full completion marker in the controller log.
A timeout preserves the partial logs and counts as a failure.
An absent result is incomplete. Keep these runs separate from the D1 lab.

### Review a classroom campaign

Use the actual directory printed by the `all` command. This exporter
rebuilds the run record from the individual results and checks it against
the stored summary before producing the offline report.

```powershell
python -B tools/classroom_report.py .tmp/classroom-<id> outputs/classroom/<id>
```

Open `TULPAR-classroom.html` and use the run record filter to find
failures and requests to repeat. The accompanying `TULPAR-classroom.json`
contains the numerical observations. It excludes spoken prompts, replies,
camera frames and local folder paths. Each `returns.json` measures horizontal
distance to the saved departure position. The lesson checks allow 8 cm,
the itinerary and inspection checks 6 cm. The five inspection returns
also require heading error below 0.1 rad. Missing checks stay in the
denominator and failed checks cannot contribute successful measurements.

### Manual check

The classroom tests load the exported world and check routes to all registered
destinations, interruptions, invalid proposals, sensor faults, map updates and
camera handling. For a live routing check, order a trip to the back and drag a
chair partway into the aisle in Webots. Expect a new route or a controlled stop.
Try "Hold on", then "Resume". Verify that "Stop" also clears the saved task.
The unit tests use simulated inputs and do not measure live microphone accuracy.


### Follow-up turns

Ask for a choice such as “Go to the door or the windows and wave”, then say
“the door”. The robot waits for a destination for 20 simulated seconds and
keeps the requested gesture. Desk questions accept a row and side in separate
turns. “Actually go to the board” replaces the active task. “Do not go to the
board” cancels motion and pending actions. “How much farther?” uses the
current route, including detours. “Which model are you using?” reads the local
configuration without calling the language model. The configured name cannot
verify a model's parameter count. Inferred travel still needs confirmation.


### Reading the instruments

Press J in the Aktobe world to open the local panel. The six plots show
the last four simulated seconds. Amber indicates the angle sent to the
motor during a controller step and turquoise shows the position sensor
reading available on that step. The two samples can differ during normal
motor travel. Only measured angles drive the illustration. The interaction
timeline uses a common origin in simulation time. A dash means no onset
was measured. A partial or single-channel observation has no spread.
