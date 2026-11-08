# Webots runtime validation

This record separates behaviours observed in Webots from unit-test results and from work that still needs evaluation. It does not claim results for a physical robot.

## Environment and method

- Simulator: Cyberbotics Webots R2025a, using the project scene and controller.
- Run: single-run controller integration checks on 8 November 2026 (UTC), followed by a synthetic-audio check on 9 November 2026.
- Local dialogue backend: Ollama `qwen3:4b` was available and returned a valid structured response.
- Commands in the checks were passed to the controller's spoken-text dispatch function. This exercised command policy, camera recognition, scene navigation, safety gates, Webots devices, and event logging, but bypassed microphone capture and speech recognition.
- No raw audio or conversation text was saved in the test record.

## Observed results

| Check | Observed result | What this establishes |
|---|---|---|
| Synthetic speech recognition | Two Windows SAPI-generated 16 kHz mono utterances were passed through the project's WebRTC VAD and Vosk model. “Drive to the yellow marker” was transcribed with mean word confidence 0.902, passed the 0.70 acceptance threshold, and resolved to `target-A`; “stop” was transcribed with confidence 1.0 and accepted by the safety-command exception. The generated WAV files were removed after the check. | This exercises the offline audio-frame, VAD, Vosk, confidence-filter, and intent-resolution path with synthetic speech. It is not a microphone-device test or a measure of recognition accuracy across speakers, accents, noise, or varied wording. |
| Recognised marker approach | The robot camera recognised `target-A`; the navigation command was accepted and Webots logged `approach: arrived` after 25.984 s of simulated time. Robot XY at arrival was approximately (0.631, 0.323) m; marker centre was (1.35, 1.15) m; centre distance was 1.096 m. | The drive controller moved the robot in Webots and stopped at its configured geometry-aware standoff. It does not measure microphone intent recognition or general object detection. |
| Stop while moving | Webots logged Stop confirmation 0.096 s after the controller received the command. Measured position drift after command was 0.0002 m. | The controller's simulated braking and confirmation path worked in this run. The command was injected after transcription, so this is not speech-to-stop latency. |
| Switch to tabletop | The voice-command dispatch changed the mode and transferred the robot to a simulated pose at z = 0.575 m. | The placement state transition and pose transfer worked in Webots; this is not a physical tabletop locomotion test. |
| Movement request in tabletop mode | The target request was rejected with `rejected_tabletop`; the robot pose remained stable within the 0.03 m check threshold. | The mode safety gate prevented floor navigation in tabletop mode. |
| Greeting | `say hello` completed. Webots logged voice output, face emotion, and arm gesture start, followed by `greeting: completed`. | The simulated greeting action and its constituent outputs completed in the controller. This check did not calculate audiovisual synchronisation error. |
| Open conversation through the controller | A generic conversational input was passed to the controller. The local model returned a valid response; Webots logged `local_dialogue: spoken`, a Speaker response start, and matching face and arm emotion updates (`neutral` in this run). | The Ollama-to-controller-to-Webots output path completed. The input was injected after transcription, so this did not measure microphone-to-dialogue performance or prove that the response audio was audible to a listener. |

These are single-run functional observations, not a statistically meaningful performance evaluation. Webots also emitted warnings that optional sound assets could not be fetched in the restricted environment; this did not prevent the controller behaviours above from completing.

## Still to validate

- Repeat the functional checks over the planned technical-trial set and retain the observed trial results.
- Measure microphone transcription and intent accuracy with live spoken commands, including rejection of unclear or low-confidence speech.
- Measure microphone-to-action response and spoken dialogue latency over multiple runs, with warm and cold local-model starts.
- Runtime-test the llama.cpp backend if it remains a supported deployment option.
- Test carpet traction, turning, stopping distance and repeated braking across the configured floor materials.
- Measure face, arm, and speech synchronisation rather than treating successful channel starts as proof of synchrony.
- Keep all conclusions scoped to the simulated Webots robot; hardware validation is a separate future stage.
