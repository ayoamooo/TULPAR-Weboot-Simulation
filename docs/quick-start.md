# Running the Aktobe classroom

Use Webots R2025a on Windows with Python 3.11 or later. Configure Webots
to use the interpreter in which you install the project dependencies.
See [voice setup](voice-setup.md) for the local English Vosk model and
[optional speech setup](aktobe.md#optional-local-speech-setup) for Whisper.

From the repository root, run `python -m pip install -e ".[voice,vision]"`.
Start Ollama with `qwen3:4b` installed for conversation. The optional
`qwen2.5vl:3b` model describes objects. Reading signs requires English OCR
on Windows. The launcher does not download model weights.

Open `START-AKTOBE.cmd`, select real-time playback (1×) and click inside
the 3D view. Speak in English, or press **K**, type an instruction and
press **Enter**. The first open question may take longer while the dialogue
model loads. Stop remains available during loading.

The classroom opens the microphone in the background. While the device is
starting, use the keyboard. If capture stalls for two seconds, TULPAR tries
to reconnect after 0.5, 1.5 and 4 seconds. Wait for a ready input and say
the whole request again. An incomplete utterance from before the gap is
discarded. If the retries run out, check the Windows default input, then
restart the controller. The controlled lab uses synchronous setup so a
missing device cannot silently invalidate an acoustic measurement.

Run `CHECK-TULPAR.cmd` for a local dependency check and resource summary.
On a busy machine, set `$env:TULPAR_ASR_THREADS = "2"` in PowerShell before
launching the classroom from that window. The default per-decoder CPU
budget is half the logical processors, limited to four threads.

| Key | Action |
| --- | --- |
| K | Type an instruction |
| C | Cycle camera views |
| V | Toggle speech feedback |
| J | Open or close the local panel with the map, camera and joint readings |
| T | Switch between floor and tabletop mode. Travel is disabled on the table. |
| S | Stop and cancel the task |
| E | Toggle the emergency lock. Unlocking does not resume the previous route. |

In the **J** panel, **Expression · speech** shows the input peak in dBFS
before filtering. Watch for a rise when speaking. A silent signal means
frames are arriving with essentially zero amplitude. A stalled stream means
frames have stopped arriving. If you see an input gap, pause and repeat the
whole instruction. Move back slightly if the meter reports near clipping.

The panel identifies the active local recogniser. After a voice turn,
**Voice to reply** measures the interval from the last voiced frame to
the first Webots playback indication. **Decode to reply** starts later,
at recognition, when a voice endpoint is unavailable. Neither reading
measures the moment sound reaches the listener.

## Trying a task

Ask “Between the bookshelf and the board, which is closer?” Follow with
“Go to the closer one and nod.” Ask “Why did you choose that?” before
confirming. Say “Yes” to proceed or “No” to cancel.

For a longer trip, try “Visit the board and nod, then the screen and wave,
then come back.” Confirm the route. While travelling, say “Add the door
before the screen.” The robot stops and proposes the revised order.
It keeps each gesture with its original destination. Say “in any order”
to let it choose the route. A trip can contain up to four stops and eight
actions, plus a return.

To interrupt a reply, try “Hey robot, how many chairs are in this room?”
During travel, say “Actually, go to the bookshelf instead.” “Hold on”
pauses the trip. “Resume” recalculates the remaining path from the current
position. “Stop” cancels it.

## Looking at the room

Ask “What are we studying today?” Confirm the trip to the screen, then ask
“Can you explain that?” To check memory, say “Go to the bookshelf and look
at it, then come back and tell me what you saw.” Ask “What did you see at
the bookshelf?” to recall the last observation. Request another visit for
a fresh reading. Small or tilted lettering can be difficult to read.

Move a chair in Webots and ask “What changed in the room?” The robot
gets positions from the simulator. It cannot establish whether a chair
is occupied from these coordinates.

## Checking the microphone

For a short local check, use a quiet room and the laptop speakers. Check
that the selected playback device is audible. Run the following command
from the repository root with Webots and Ollama available.

```powershell
python -B -m tools.acoustic_check --speaker-mic
```

This opens an isolated classroom and plays four synthetic phrases through
the speakers. The local microphone is open only during the check. Only a
matching question or Stop can reach the controller. The diagnostic stores
match flags, frame counts, failure stages and timings in
`.tmp/check-acoustic-*/acoustic.json`. It saves
neither microphone samples nor transcripts. A muted output or headphones
can leave the microphone with no test signal. This check is separate from
the synthetic trials and does not measure human pronunciation.

For a second diagnostic use `python -B -m tools.acoustic_check --speaker-mic --profile clear`.
This profile slows the synthetic voice by one SAPI step and multiplies the
sample amplitude by 1.5 with clipping protection. It leaves the system
volume unchanged. It uses a longer interruption and “Please stop”, and
accepts equivalent complete chair-count questions. The default profile
requires the original wording. Report the two scores separately because
both the inputs and the matching criteria change.

If the input stream drops audio, wait for a short silence and repeat the
whole request. TULPAR discards the interrupted phrase to avoid acting on
part of an instruction. Stop remains available during recovery.

## If the robot waits

For a one-hour stability check install the diagnostics extra with
`python -m pip install -e ".[diagnostics,evaluation]"`, start Ollama and run
`python -B -m tools.classroom_checks soak`. The runner decodes four
synthetic prompts once and repeats the resulting requests every minute.
It checks dispatch, stationary position and controller memory. It does
not capture microphone input or test continuous recognition. Keep the
computer awake throughout. Set `TULPAR_DIALOGUE_KEEP_ALIVE=5m` to release
idle model memory earlier than the 15-minute default.

- **Awaiting confirmation** means the robot needs a yes or no. Let it finish
  speaking first. The normal window is 20 simulation seconds, longer on
  extended routes.
- **Waiting for clearance** means the robot is checking a blocked path.
  You can change the destination while it waits.
- **Map unavailable** means an object position could not be verified.
  Give a new instruction once the map is available again.
- **Locked** means the emergency stop or placement mode prevents travel.

If speech is unclear, repeat the full instruction, for example “Nod your
head” or “Please wave your left hand.” If typing works but voice does not,
check the default Windows microphone and the [speech configuration](voice-setup.md).
For recorded test results, see the [offline review](integrated-review.md).
