# TULPAR

TULPAR is a voice-controlled robot simulation built in Webots. In a virtual
classroom at Heriot-Watt's Aktobe campus, the robot can navigate between
desks, read a slide, answer questions and coordinate speech with its head,
arms and facial display.

![TULPAR in the Aktobe classroom](docs/assets/aktobe-classroom.png)

## Run the simulation

Use Windows, Webots R2025a and Python 3.11 or later. Follow the
[setup guide](docs/quick-start.md) to install the speech models and
configure the local dialogue server. Open [CHECK-TULPAR.cmd](CHECK-TULPAR.cmd)
to check the installation without recording audio. Start the classroom with
**[START-AKTOBE.cmd](START-AKTOBE.cmd)**. If Webots is installed elsewhere,
set `WEBOTS_HOME` in your local settings.

Click inside the 3D view. Speak in English or press **K** to type.
Try “Go to the chair closest to the bookshelf and wave.” After confirming
the route, change the destination with “Actually, go to the board instead.”
Press **S** to cancel or **J** to inspect the route and joint sensors.

| Entry point | Purpose |
| --- | --- |
| [START-AKTOBE.cmd](START-AKTOBE.cmd) | [Interactive classroom](docs/aktobe.md) |
| [START-TULPAR.cmd](START-TULPAR.cmd) | [Original laboratory](docs/laboratory.md) |
| [RUN-D1-CHECKS.cmd](RUN-D1-CHECKS.cmd) | [Reproducible laboratory trials](docs/d1-evaluation.md) |
| [START-TULPAR-SHOWCASE.cmd](START-TULPAR-SHOWCASE.cmd) | [Recorded walkthrough and gallery](docs/showcase.md) |

## Evaluation

The [version 1.0 verification](docs/d3-verification.md) maps each D1
requirement to its evidence. All 19 classroom checks and 144 laboratory
trials passed. In a separate paced test, TULPAR recognised 29 of 30
synthetic requests on the first attempt. One noisy command needed
clarification. The [earlier comparison](docs/validation-2026-12-29.md)
records how the greeting motion and timing changed during development.

To run the full test suite, install the audio research dependencies as well.
Use Python 3.11 or 3.12 from the repository root.

```shell
python -m pip install -r research/audio_eval/requirements.txt -e ".[voice,vision]"
python -B -m unittest discover -s tests -q
```

The [offline review guide](docs/integrated-review.md) explains how to inspect
trial records, camera images and measured joint angles.

## Project structure

- [controllers](controllers/) connects the robot to Webots.
- [core](core/) handles speech, dialogue, planning, navigation and motion.
- [worlds](worlds/) and [protos](protos/) contain the scenes and robot model.
- [research](research/audio_eval/README.md) documents the audio experiments.
- [tools](tools/) contains asset generators and evaluation utilities.

See the [architecture](docs/architecture.md) and [classroom references](docs/classroom-references.md)
for implementation details and source credits.
