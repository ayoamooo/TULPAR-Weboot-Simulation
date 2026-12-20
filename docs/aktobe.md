# Heriot-Watt Aktobe classroom

Open [START-AKTOBE.cmd](../START-AKTOBE.cmd) in Windows, or load
[tulpar_aktobe.wbt](../worlds/tulpar_aktobe.wbt) in Webots R2025a.
The launcher uses the existing [local speech configuration](voice-setup.md).
Click inside the 3D view for keyboard input. The classroom starts in floor mode,
with no scripted actions and the text overlay hidden.

| Request | Key | Behaviour |
| --- | --- | --- |
| Go to the screen | 8 | Approach the display on wheels |
| Go to the board | 9 | Approach the teaching board beside the windows |
| Go to the desk | 0 | Approach the teacher's desk |
| Stop | S | Stop the tracks |
| Wave hello | G | Greet the operator |
| Switch to tabletop mode | T | Toggle between the desk and the starting point in the aisle |
| Change the external view | C | Cycle through the front, rear, overhead, follow and portrait views |
| Show voice feedback | V | Toggle speech, status and recognised targets |

The camera checks for a registered Webots recognition object before the controller
reads its simulated position. A missing target triggers a bounded turn to search.
The controller steers directly and keeps a stopping margin based on the object's
footprint. It can stop for an obstruction but does not plan detours between desks.
Use the floor start for a clear path to each destination. Driving is disabled
on the tabletop. The simulated pointing operator, marker trials and scripted
showcase remain in the [lab](../worlds/tulpar_demo.wbt).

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
For new textures, run `python tools/aktobe_materials.py` with NumPy and Pillow.
Fonts are resolved from the local Arial and Times families or DejaVu.
The classroom uses static collision geometry and the existing TULPAR model.

## Verification

Run `python -m unittest discover -s tests -q`. To repeat the interactive
check, wait until the camera has recognised the targets, issue one navigation
request, wait for the arrival response and press T twice before the next run.
From the aisle start, the three synthetic English requests above passed the
local Windows SAPI → VAD → Vosk → Webots check with Microsoft Zira and
vosk-model-small-en-us-0.15. Each reached its stopping distance separately.
This check does not measure microphone accuracy or general navigation success.
