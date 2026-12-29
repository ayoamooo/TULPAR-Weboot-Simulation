# Development roadmap

## Product priorities · 29 December 2026

All seven priorities were completed for the tested scope on `640be80`.
See the [measurements and limits](validation-2026-12-29.md) and the
[offline review guide](integrated-review.md).

The baseline for this pass is `838a2b9`. The previous five close-out
tasks established a reproducible evaluation on `d3b66cd`. That evidence
describes a particular build. Use fresh evidence for changed behaviour.
Keep the Aktobe room, furniture and laboratory protocol unchanged.

| Priority | Work | Evidence required |
| --- | --- | --- |
| P0 · 1 | Intent and memory | Resolve new comparisons from the live map, refer to the selected object, explain a decision without changing a task and handle incomplete evidence. Test ambiguous turns, changed data and negation. |
| P0 · 2 | Voice | Measure a sustained stream of synthetic speech, pauses, interruption, short turns and background noise. Measure warm and cold latency and preserve a separate Stop path. Report microphone limitations separately. |
| P1 · 3 | Behaviour | Coordinate gaze, head and arm motion with changes in task and speaker state. Verify transitions, limits, interruption and a return to rest. |
| P1 · 4 | Industrial design | Refine the robot alone. Inspect rendered geometry at several angles and at working distance. Protect sensor sightlines, moving joints and collision geometry. |
| P1 · 5 | Vision | Improve reading from the virtual camera and measure latency. Verify a changed title, object checks, uncertainty on unclear images and cancellation. |
| P1 · 6 | Trained audio models | Compare both exported pilots against local synthetic examples. Keep unverified keywords and acted vocal labels out of motor control and avoid inferring a person's mood. Record whether the results support deployment. |
| P2 · 7 | Integration | Run unit tests, Webots classroom checks and the original 144 D1 trials in real time. Audit the logs, publish offline reports and verify CI. |

Acceptance applies to the tested tasks. Open-ended English and real-room
acoustics have no universal pass rate. Preserve all failed runs separately.

The current [six-stage classroom plan](embodied-plan.md) links navigation,
conversation, inspection and measured behaviour to the [Webots results](webots-validation.md).
For daily use, open the [interactive Aktobe classroom](aktobe.md).

## Earlier laboratory milestones

1. **Scene and robot model** — source includes a 0.60 m target height, a screen surface driven by the Webots Display texture, a forward-facing camera, side-on/overview/overhead/robot-follow viewpoint presets, two recognition-labelled markers, exposed driven wheels, and fixed two-finger claws; visually checked in the automatic showcase scene.
2. **Physics and movement** — four simulated drive wheels are connected to the controller. Webots R2025a runtime checks have confirmed floor movement, arrival at a recognised marker's geometry-aware standoff, a spoken-command stop, and a safe pose transfer to tabletop mode. The measured stop confirmation was 0.096 s in simulation, with 0.0002 m post-command drift in one run. Floor, carpet, and tabletop use distinct contact materials, but carpet traction and repeated braking performance still need dedicated trials; these are simulation results, not physical-robot measurements.
3. **Interaction state** — the operator can request floor or tabletop placement by voice. Trial starts reset a repeatable pose; stop trials begin with an approach in progress, and a pass requires the relevant arrival, confirmed stop, or completed greeting state. Emergency-stop state, animated face states, and one-retry range-sensor fail-safe are implemented in source.
4. **Local voice and dialogue** — Vosk microphone capture waits for the audio stream to become ready and reports runtime stream failure instead of continuing to claim voice input is active; partial-result Stop handling, a latched emergency stop, spoken mode selection, direct greeting/emotion phrases, bounded in-memory conversation context, structured local-model replies, validated facial emotion, and Webots speech output are connected in source. A synthetic SAPI audio check passed through VAD and Vosk, and a separate Webots runtime check verified a Qwen3:4b/Ollama reply reaching the controller, Speaker API, face, and arm. Marker navigation, Stop, tabletop rejection, and a completed greeting were also verified using controller-dispatched transcript text; these checks did not measure microphone-device accuracy or mic-to-navigation reliability. Clear requests to move to a named marker, bench, or potted plant are resolved locally without an LLM call; controller-side checks still require fresh camera recognition, floor mode, and a cleared emergency stop. Both Ollama and llama.cpp endpoints are supported for conversation, but the llama.cpp path still needs runtime validation. Dataset-trained Speech Commands and RAVDESS pilot models are exported locally with held-out test metrics, but are not connected to live control because their scores do not support reliable natural-language commands or ground-truth emotion recognition. See [runtime validation](runtime-validation.md) for the measured Webots checks and their limits.
5. **Vision and pointing** — one-second Webots recognition gates approach-to-operator on a visible operator and selects a labelled marker from the simulated shoulder-to-fingertip image ray; navigation uses simulator world pose, and missing or ambiguous detections are rejected. Real human pose estimation remains future work.
6. **Legacy pilot and trial logging** — the original 40-trial keyboard recorder keeps manual outcomes and trial-tagged events. The D1 evaluation superseded this protocol.

The current D1 protocol uses [144 synthetic runs](d1-evaluation.md). Its manifest, instrumented Webots controller, pilot profile and summary tools are available. The original 40-trial keyboard recorder belongs to the earlier plan.
