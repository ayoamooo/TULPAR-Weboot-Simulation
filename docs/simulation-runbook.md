# Manual laboratory trials

This guide covers the original 40 manually scored Webots trials. For the
144 automated trials, use the [D1 evaluation guide](d1-evaluation.md).

## 1. Prepare the run

1. Open `worlds/tulpar_demo.wbt` in Webots R2025a or a compatible later release, then start the simulation in real-time mode.
2. Confirm that the robot, operator, both targets, and the test area are visible in the default side-on view. Press `C` to cycle through the room overview, overhead, and robot-follow views.
3. Confirm that the range sensor is not in fault mode and that the emergency stop is clear. If either is active, clear it before starting a trial. `F` toggles the simulated sensor fault; `E` toggles the simulated emergency stop.
4. For voice-command trials, configure the local English Vosk model as described in [`voice-setup.md`](voice-setup.md), and confirm that the microphone is enabled in the Webots controller. Keyboard shortcuts can check the scene and action logic, but they do not count as voice-recognition trials.
5. The controller saves observed outcomes to `logs/technical-trial-results.csv` and event timings to `logs/tulpar-events.jsonl`. These files are created when the controller writes the first result or event. Keep the original files with the run; do not edit results to make a trial pass.

## 2. Controls

| Input | Action |
|---|---|
| `5` | Start the next unrecorded trial and hear its prompt |
| `6` | Record pass, only after the required behaviour has completed |
| `7` | Record fail; stop the tracks, cancel the arm wave, and end the active trial |
| `1` | Development shortcut: approach the recognised operator |
| `2` | Development shortcut: approach the marker selected from the simulated pointing pose |
| `3` / `4` | Set the simulated pointing pose toward target A / B |
| `S` | Stop the tracks; use the spoken word “stop” for a voice trial |
| `G` | Start the greeting wave; use “say hello” for a voice trial |
| `T` | Switch between floor and tabletop mode; only between trials |
| `C` | Cycle scene camera views |

The controller handles “stop” immediately and keeps the existing repeatable trial commands available. Outside the scripted trial prompts, direct requests to move to a named registered object, such as “move to the yellow marker”, “drive to the bench”, or “approach the potted plant”, are parsed locally without an LLM call. The controller still requires that target to be visible in a fresh camera-recognition frame, floor mode, and a cleared emergency stop. It stops at a target-footprint-aware distance that accounts for the front range sensor's threshold; the sensor remains an independent obstacle guard. The model cannot send coordinates or motor commands. Use the microphone for a voice trial; use a keyboard shortcut only for placement, setup, or troubleshooting.

The microphone remains active while the Speaker is talking so that spoken Stop and emergency-stop commands can still be recognised. Other transcripts are ignored during robot speech and for a short tail interval to prevent TULPAR from responding to its own voice. Wait until the response finishes before giving the next ordinary command.

## 3. Run the planned trials

The plan is in [`../scenarios/technical-trials.csv`](../scenarios/technical-trials.csv). The controller selects the next unrecorded ID automatically. Start each trial with `5`, follow the spoken instruction, observe the outcome, then press `6` or `7`. A trial marked fail is complete in the plan and is not silently retried under the same ID.

| Trial IDs | Scenario and placement | Procedure | Pass condition |
|---|---|---|---|
| T01–T10 | Approach operator, floor | Press `5`; say “come to me” after the prompt | Robot starts moving only after the command and reaches the operator’s recognised approach point without a safety rejection |
| T11–T20 | Approach marked target, floor | Press `5`; use `3` or `4` as named in the prompt; then say “go to that marker” | Robot selects the prompted target and reaches its approach point; an incorrect target is a fail even if it moves |
| T21–T30 | Stop, floor | Press `5`; wait until the tracks are visibly moving; say “stop” | Tracks stop following the command and the controller confirms wheel-speed stability; do not use `S` to score a voice trial |
| T31–T35 | Greeting, tabletop | Switch to tabletop mode with `T` before starting T31; press `5`; say “say hello” | Tracks stay locked; spoken greeting, face response, and non-contact arm wave complete |
| T36–T40 | Greeting, floor | Switch back to floor mode with `T` before starting T36; press `5`; say “say hello” | Tracks remain stopped; spoken greeting, face response, and non-contact arm wave complete |

For T11–T20, target A and target B alternate, five each. Use the key stated in the trial prompt to position the virtual pointing gesture. That key is a repeatable simulator input, not a test of real human gesture recognition.

If a trial fails or cannot safely continue, press `7`. The controller cancels the active simulated motion or gesture before writing the fail row. If a safety fault occurs, stop the simulation and resolve it before continuing. Do not mark pass until the stated criterion is visible and the relevant controller event has been recorded.

## 4. Review the recorded data

After the run, from the repository root execute:

```powershell
python -m core.trial_analysis
```

The summary uses only rows and events that were recorded. It reports unmeasured values as unavailable rather than filling gaps with estimates. Check that each planned ID appears once in the results CSV and compare the logged outcome with the visible run before using any figures in the report.

### Reading the event log

- Movement response: valid command receipt to the first simulated drive command. The event log stores this as `movement.started.response_time_s`.
- Stop time: valid stop receipt to all four wheel sensors remaining below 0.05 rad/s for three consecutive samples. This is a simulated wheel-motion estimate, not a physical braking measurement.
- Front range safety: the Webots sonar surrogate treats the configured maximum-range return as a clear path, pauses and retries once on an invalid reading, stops on a second consecutive invalid reading, and stops for an obstacle within 0.25 m of the sensor. This is a controller fault-injection check, not a validation of the physical VL53L0X.
- Surface contact: the scene assigns separate track-to-floor, track-to-carpet, and track-to-table Coulomb friction settings. The current coefficients (0.85, 1.15, and 0.95 respectively) are provisional simulation inputs, not measured material values; compare motion on both surfaces during the pilot and revise them before interpreting results.
- Greeting response: valid greeting receipt to the first simulated shoulder movement. The event log stores this as `greeting.gesture_started.response_time_s`.
- Synchronisation: compare the simulated timestamps of `voice_output.started`, `face_display.emotion_started`, `arm_pose.emotion_started`, `movement.started`, and `greeting.gesture_started` where those channels are active. No physical actuator or audio onset is measured by Webots timestamps.

## 5. Simulation limits

- Voice trials depend on the local Vosk model and microphone working in the Webots controller process. Without them, keyboard controls test action logic only.
- The marker gesture and target labels are simulated. The run does not validate a physical camera’s human-pose or pointing accuracy.
- The approach uses Webots recognition and simulator pose data as documented in the [laboratory guide](laboratory.md); it does not demonstrate fully autonomous navigation in an unstructured room.
- Material friction values, sensing behaviour, stopping measurements, and timing remain simulation results or provisional inputs. They must not be presented as measured physical hardware performance.
