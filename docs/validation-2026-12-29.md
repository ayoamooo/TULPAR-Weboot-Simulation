# TULPAR verification, 29 December 2026

The [plan](roadmap.md) separates the interactive Aktobe robot from the
fixed [D1 laboratory](d1-evaluation.md). These tests used a virtual Webots
camera and synthetic English speech on one Windows machine. The model server
ran locally. No person was recorded. The [review guide](integrated-review.md)
explains how to repeat the experiments and inspect the evidence.

## Integrated result

Runtime `640be80` passed 464 unit tests, all 19 checks in
`classroom-3939c2a200` and all 144 real-time D1 trials in experiment
`0a8d7271b2f84412bc3fd8e6f88c6ea6`. The earlier run on `7e0bfd3`
is recorded below for comparison. Both laboratory runs used the same
world, Vosk weights, stimulus order, scoring rules and thresholds.

| D1 measure | Before the greeting change | Final runtime |
| --- | ---: | ---: |
| Correct outcomes within response limits | 144/144 | 144/144 |
| Required signals observed | 402/402 | 402/402 |
| Dispatch spread within 250 ms | 134/134 | 134/134 |
| Measured onset spread within 250 ms | 134/134 | 134/134 |
| Maximum measured spread | 200.6 ms | 209.9 ms |
| Confirmed stops within 200 ms of simulation time | 10/10 | 10/10 |

The interactive classroom uses a separate head controller setting.
Reducing the speech accent during a wave and increasing the lift response
reduced the measured neck delay from 192 to 128 ms of simulation time in
the paired development checks. The independent final campaign measured
all six greeting spreads between 108 and 152 ms in wall time.

The final classroom run took 0.500 s from the last detected speech frame
to the chair count reply, 0.516 s for the overlapping count and 2.140 s for
the gravity explanation. One itinerary required clarification. The camera
read all seven labels correctly both in Webots and on replay. The separate
continuous recognition checks matched 29/30 intents and 18/18 rephrased
turns. No turns were lost or duplicated. The word “Wave” in the 12 dB
condition led to a request for clarification. The results cover synthetic
speech from one voice and do not establish performance with a live microphone.

## Development observations

### Understanding a request

In `classroom-4a737df903` on `7e0bfd3`, the request “Could you go to the
chair closest to where the books are kept and wave?” required the controller
to identify the shelf, rank the chairs and keep the gesture associated with
its destination. A separate calculation using the simulated chair positions
checked the choice. The robot proposed the outer chair on the door side of
row four, waited for confirmation, drove to it and waved.

A change of destination while moving replaced the desk nearest the door
with the one nearest the board. The robot stopped the first trip, requested
confirmation and reached the second desk. Asking for a seat near a place
to wash hands prompted a question about the landmark. No motion followed.
The classroom map uses privileged supervisor coordinates. This is a test of
reasoning over registered objects in simulation.

The two-stop request initially produced a disagreement between “nod” and
“not”. The robot asked for the complete instruction again and stayed put.
After the repeat and confirmation it waved at the chair, nodded at the desk
and returned to within 2.28 cm of its departure point. This counts as one
clarification. Across thirteen returns the final position error ranged from
2.06 to 2.75 cm.

### Voice and interruptions

The original paced stream on `6cd03c2` delivered 25 of 30 intended results
on the first attempt and missed four turns. A repeat after the changes to
noise handling, second-pass recognition and gesture clarification delivered
29 of 30, with no dropped or extra turns. At 12 dB the single word “Wave”
remained unclear. A separate set of 18 explicit gestures, withdrawals, pauses
and controls produced 18 matching intents. Both development checks used
the same speaking rates and noise levels. The earlier file omitted the
random seed, so the noise waveforms cannot be verified as identical.
These counts do not measure human speech accuracy.

The following Webots observations come from `7e0bfd3`. Times are in
wall-clock seconds. The first five rows begin at the last frame marked
as speech. The early Stop recogniser has a different starting event.

| Request | Recognition | Decision | Speaker startup | Total to playback |
| --- | ---: | ---: | ---: | ---: |
| Explain gravity | 0.344 | 1.438 | 0.250 | 2.032 |
| Count chairs | 0.406 | 0.031 | 0.047 | 0.484 |
| Interrupt a reply and count chairs | 0.422 | 0.047 | 0.031 | 0.500 |
| Change destination on the way out | 0.594 | 0.016 | 0.343 | 0.953 |
| Change destination on the way back | 0.609 | 0.000 | 0.344 | 0.953 |
| Stop, starting at recognition | Excluded | 0.015 | 0.047 | 0.062 |

The overlapping count silenced playback 47 ms after the address cue. On the
two changes of destination, braking commands followed the last voice frame
by 0.610 and 0.609 s. The corresponding confirmations of rest came at 1.016
and 1.047 s. The interval from brake command to confirmed rest was 0.096 s
on the simulation clock. The Stop acknowledgement above measures
speech playback only.

The six **typed** follow-ups in the conversation check took a median 1.316 s
to dispatch. Cancelling the earlier explanation released its worker in
0.050 s. The check verifies topic continuity and that the wheels remain
idle. It cannot determine the accuracy of arbitrary generated replies.

### Reading signs

Two bookshelf inspections on `1ed3a07` returned uncertainty. The route
and memory checks passed because the robot returned and recalled what it
had reported. An independent check of the actual lettering exposed the
misses. The original frames remain in the local development records.

The reader now processes narrow signs at three moderate scales, with a
different correction for strongly foreshortened panels. Two readings
must agree. No reference words enter the controller. In the next campaign
on `7e0bfd3` all seven live observations and all seven replays matched.
The five timed inspections took 0.828 and 0.969 s at the shelf, 0.766 s
at the screen, 0.984 s at the board and 0.922 s at the desk. These intervals
exclude travel and speech.

Replaying the saved frames took a median 0.435 s. A separate card read
“Tidal energy”. The reader returned no text on the blank or degraded
controls. Cancelling a running reader released the native process in
59 ms. The next reading succeeded. The saved frames exercise the same
room and signs used during development.

### Head and arm timing

In the initial `7e0bfd3` robot check, six encoders produced 1,160 samples
each. The opposite arm and the emergency hold showed no drift at the
recorded precision. The largest resting error was 0.00566 rad.

The classroom instrument check measures the first visible changes of the
face, arm, head and speaker. Three pairs of greetings ran with the panel
open and closed. Five spreads met 250 ms. One greeting with the panel
open took 294.03 ms between its earliest and latest signals in wall time.
The neck moved last, after 192 ms of simulation time. This extra four-output
test has a different channel set from the D1 laboratory.

### Audio model selection

The [isolated keyword and vocal probes](../research/audio_eval/README.md#interpretation)
showed that the two exported pilots were unsuitable for controlling travel
or interpreting the operator’s mood. They remain offline. Vosk, the optional
Whisper pass and the local dialogue model have distinct roles in the
interactive system.
