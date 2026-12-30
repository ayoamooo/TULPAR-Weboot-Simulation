# Reproducing the D1 evaluation

For free conversation, open `START-TULPAR.cmd`. The robot waits for the operator.
The separate evaluation launcher below runs a finite set of synthetic utterances
and closes its Webots instance on completion. Save work in other simulations first.

## Windows setup

Use Webots R2025a with Python configured as described in [voice setup](voice-setup.md).
Install the local English Vosk model and an English Windows SAPI voice. From the repository
root, use the same Python interpreter that runs the Webots controller.

```powershell
python -m pip install -e ".[voice,evaluation]"
.\RUN-D1-CHECKS.cmd
```

This pilot exercises two approaches, two stops, four blocked requests and three
expressions. Its 11 checks do not require a dialogue server. The microphone,
keyboard commands and automatic tour are disabled throughout evaluation.
Windows generates mono 16 kHz audio in memory. The frames go through the same
voice activity detector, Vosk decoder and command handling as microphone input.

For dialogue tests, start a local Ollama server with `qwen3:4b` installed.
Use a dedicated instance because cold trials unload the selected model.
The interactive llama.cpp option does not support this load-state protocol.

```powershell
.\RUN-D1-CHECKS.cmd dialogue-1-1
.\RUN-D1-CHECKS.cmd dialogue-1-cold
.\RUN-D1-CHECKS.cmd full
```

Each command starts an independent experiment. The first two commands run one
question each. The third runs all 144 trials in real time. Keep the computer awake
and avoid concurrent model use. For a reproducible comparison, keep the same
voice, model, scene, software versions and machine load across experiments.

## Trial design

| Group | Design | Trials |
| --- | --- | ---: |
| Approach | 2 starts × 2 markers × 3 phrasings × 5 repeats | 60 |
| Stop | 2 starts with the robot moving × 5 repeats | 10 |
| Reject or clarify | Unknown target, ambiguous target, tabletop, emergency lock × 5 | 20 |
| Expression | 3 labels × 2 phrasings × 5 repeats | 30 |
| Warm dialogue | 4 questions × 5 repeats | 20 |
| Cold dialogue | 4 questions × 1 repeat | 4 |

[The catalogue](../core/experiment.py) fixes the prompts and expected outputs.
Seed 42 interleaves the first 140 trials. Warm trials prime the dialogue model
before the timed input. Each cold trial verifies that the model is unloaded.
To reproduce one case, pass its exact `run_id` from the manifest to the launcher.

## Audit a run

Each folder under `logs/<experiment_id>/` contains a manifest, an event stream
and, on completion, a summary. Use the actual folder name in this command.

```powershell
python -m core.evaluation_report logs/<experiment_id>
```

Check the planned and passed counts, outcome distribution and missing channels
before interpreting durations. Missing trials count in the denominator. Each timing
has its own valid observation count. Threshold results are separate from functional
outcomes. Keep pilot, individual debug runs and full experiments separate.

- Response time starts at the end of the synthetic stimulus. It ends at the movement
  request, stop command or speaker request, as appropriate. Compare direct responses
  with 2 s and warm dialogue with 5 s. Cold starts have a separate 60 s limit.
- Channel spread measures controller requests for the expected outputs within 250 ms.
  For dialogue, this uses the final expression after the thinking pose. The speaker
  playback flag comes from Webots. Neither signal measures audible onset at a listener.
- The approach deadline is 60 simulated seconds. Stop confirmation requires three
  consecutive wheel samples at or below 0.05 rad/s. The 200 ms stop target runs
  from command dispatch, excluding recognition latency.
- A dialogue pass checks the response structure and output labels. Review spoken
  answers separately for relevance. On new runs the local dialogue event also
  carries an `answer_coverage` category. This screens for terms related to
  each test question and flags a few incompatible claims for review. It never
  changes a trial verdict. A topic match does not prove factual accuracy.
  The checks cannot establish microphone accuracy,
  user satisfaction, emotion recognition accuracy or physical robot performance.

The manifest contains fixed synthetic prompts. No microphone recordings, live
transcripts or generated replies are saved in these logs. Keep experiment folders
local and out of source control.

## Build a reviewable report

Run this after a full experiment has written its summary. Provide the actual
execution mode used at launch. The manifest does not record it automatically.

```powershell
python -B tools/d1_report.py logs/<experiment_id> outputs/d1-control/<experiment_id> --mode realtime
```

Open `TULPAR-validation.html` locally or analyse `TULPAR-D1.csv`. Both work
offline. Select a trial to compare logged requests and observed onsets from
the same interaction on a shared time axis. Each trial uses its own time
window starting at the first plotted signal. The exporter checks the full catalogue, experiment IDs and duplicate
results, then rebuilds the timing fields from each stimulus and the resulting
events. It checks the stored summary against those rows. Missing results remain
in the denominator. The reported outcome labels come from the controller.

The additional onset column follows the interaction ID of the first spoken
response. For every expected channel it requires both a dispatch after the
stimulus starts and a matching onset before the result. This excludes the
neutral reset, an earlier thinking pose and later arrival announcements.
The spread uses wall time between the earliest and latest matched signals.
A missing signal leaves the spread blank. Single-channel trials have no
spread. This supplementary calculation does not change the original D1
dispatch criterion. An observed face update or a joint threshold crossing
is a simulator signal, not a measurement of human perception.
