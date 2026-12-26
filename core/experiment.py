"""D1 synthetic test catalogue and local Windows voice inputs."""

from dataclasses import asdict, dataclass
import hashlib
import json
import random

from core.voice_activity import FRAME_BYTES, SAMPLE_RATE


POSES = {
    "floor-a": (-1.70, -1.10, 0.07),
    "floor-b": (-1.35, -0.35, 0.07),
    "tabletop": (-2.45, -1.65, 0.575),
}
SEED = 42
CHANNELS = ("voice_output", "face_display", "arm_pose")


@dataclass(frozen=True)
class Case:
    case_id: str
    kind: str
    prompt: str
    pose: str = "floor-a"
    target: str | None = None
    cue: str | None = None
    emergency: bool = False
    expected: str = "arrived"
    channels: tuple[str, ...] = CHANNELS


def catalogue():
    for pose in ("floor-a", "floor-b"):
        for target, name in (("target-A", "yellow marker"), ("target-B", "purple marker")):
            for i, verb in enumerate(("Go to", "Please drive to", "Approach"), 1):
                yield Case(f"approach-{pose}-{target}-{i}", "approach",
                           f"{verb} the {name}.", pose, target)
        yield Case(f"stop-{pose}", "stop", "Stop.", pose, expected="confirmed",
                   channels=("face_display", "voice_output"))
    yield Case("unknown", "reject", "Go to the fridge.", expected="clarification_required")
    yield Case("ambiguous", "reject", "Go to the marker.", expected="clarification_required")
    yield Case("tabletop", "reject", "Go to the yellow marker.", "tabletop",
               expected="rejected_tabletop", channels=("voice_output",))
    yield Case("interlock", "reject", "Go to the yellow marker.", emergency=True,
               expected="rejected_by_safety_gate", channels=("voice_output",))
    for cue in ("neutral", "happy", "sad"):
        for i, phrase in enumerate(("Look", "Show me a"), 1):
            prompt = f"{phrase} {cue}." if i == 1 else f"{phrase} {cue} face."
            yield Case(f"expression-{cue}-{i}", "expression", prompt, cue=cue,
                       expected="emotion_started")
    for i, prompt in enumerate((
        "What can you do?", "How do you move around the room?",
        "Can you tell me about your robot arms?", "Why do you have a camera?",
    ), 1):
        yield Case(f"dialogue-{i}", "dialogue", prompt, expected="spoken")


def build_manifest():
    warm, cold = [], []
    for case in catalogue():
        for repeat in range(1, 6):
            warm.append(dict(asdict(case), run_id=f"{case.case_id}-{repeat}",
                             condition="warm" if case.kind == "dialogue" else "direct"))
        if case.kind == "dialogue":
            cold.append(dict(asdict(case), run_id=f"{case.case_id}-cold", condition="cold"))
    random.Random(SEED).shuffle(warm)
    return warm + cold


def fingerprint(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


def synthesise(prompts, *, rate=0):
    """SAPI SAFT16kHz16BitMono (18), in memory only, with trailing endpoint silence."""
    from win32com.client import Dispatch

    voice = Dispatch("SAPI.SpVoice")
    voices = voice.GetVoices("Language=409")
    if not voices.Count:
        raise RuntimeError("Install a US English Windows SAPI voice.")
    voice.Voice = voices.Item(0)
    voice.Rate = rate
    clips = {}
    for prompt in dict.fromkeys(prompts):
        stream = Dispatch("SAPI.SpMemoryStream")
        fmt = Dispatch("SAPI.SpAudioFormat")
        fmt.Type = 18
        stream.Format = fmt
        voice.AllowAudioOutputFormatChangesOnNextSet = False
        voice.AudioOutputStream = stream
        voice.Speak(prompt)
        data = bytes(stream.GetData())
        if stream.Format.Type != 18 or not data or len(data) > 10 * SAMPLE_RATE * 2:
            raise ValueError("Unexpected SAPI audio format or duration.")
        # Strip the SAPI trailing digital silence so timing starts at the stimulus
        # boundary. Feed extra zero frames through the same VAD to close the turn.
        end = len(data)
        while end and data[end-2:end] == b"\x00\x00":
            end -= 2
        if not end:
            raise ValueError("SAPI produced silence.")
        clips[prompt] = data[:end]
    return voice.Voice.GetDescription(), clips


def frames(pcm):
    for offset in range(0, len(pcm), FRAME_BYTES):
        yield pcm[offset:offset + FRAME_BYTES].ljust(FRAME_BYTES, b"\x00")
    yield from [bytes(FRAME_BYTES)] * 50
