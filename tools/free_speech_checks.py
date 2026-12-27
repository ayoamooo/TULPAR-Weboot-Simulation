"""Offline English synthetic probes. No microphone, stored audio or actuator calls."""
import argparse
import sys
from pathlib import Path
from queue import Empty, Queue
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from core.classroom_plan import Plan, clean, clarification, direct_plan, infer_plan
from core.command_policy import parse_spoken_command
from core.free_speech import SpeechTurn, UnclearSpeech
from core.dialogue import DialogueError

PROBES = [
    ("Would you mind making your way to where the instructor gives presentations?", "go_screen"),
    ("I'd appreciate it if you could position yourself beside the entrance.", "go_door"),
    ("Can you park by the spot where they keep the books and give me a wave?", "go_shelf wave"),
    ("Please orient yourself towards the place where we write with chalk.", "face_board"),
    ("Would you mind acknowledging me with a small nod?", "nod"),
    ("Could you give us a cheerful smile?", "show_happy"),
    ("How about a little greeting with your left hand?", "wave_left"),
    ("I'd love to see a surprised expression on your face.", "show_surprised"),
    ("Could you make your way to the closest seat and say hi?", "go_nearest_chair wave"),
    ("I need you to head for the middle of this classroom and then look to your right.", "go_centre look_right"),
    ("Can you tell me the number of seats in this classroom?", "count_chairs"),
    ("Do we have any idea how many student tables there are?", "count_desks"),
    ("If you went to the door what would happen?", ""),
    ("Don't move towards the screen.", ""),
    ("What does it mean to nod?", ""),
    ("My friend told me to go to the blackboard.", ""),
    ("Please walk to the piano.", ""),
    ("Can you describe gravity in a few words?", ""),
]


def interpret(turn):
    text = turn.text if isinstance(turn, SpeechTurn) else turn
    if parse_spoken_command(text).action in {"stop", "emergency_on"}:
        return Plan()
    known = direct_plan(text)
    if known and (known.confirm or len(clean(text).split()) <= 3):
        return known
    return clarification(text) or infer_plan(
        text, (), "Floor mode. No prior target.", alternative=getattr(turn, "alternative", "")
    )


def audio_turns(snr=None, probes=PROBES):
    from vosk import Model, SetLogLevel
    from core.experiment import frames, synthesise
    from core.microphone import VoskMicrophone, resolve_vosk_model_path
    from core.speech_robustness import decode, edits, noisy
    from core.speech_timing import TimedTranscript
    from core.classroom_plan import room_count_query
    SetLogLevel(-1)
    path = resolve_vosk_model_path(None, ROOT)
    model = Model(str(path))
    outputs = Queue()
    listener = VoskMicrophone(path, outputs.put, print, stop_assist=True, free_speech_root=ROOT,
                              time_responses=True, read_only_query=room_count_query)
    listener.prepare_decoder(model)
    assert listener.second_pass, "Local Whisper Small files required"
    listener.second_pass.start()
    try:
        voice, clips = synthesise(q for q, _ in probes)
        print(voice, flush=True)
        deadline = time.monotonic() + 60
        while not listener.second_pass.ready:
            if time.monotonic() > deadline or listener.second_pass.closed:
                raise RuntimeError("Whisper could not start")
            time.sleep(.05)
        old_errors = new_errors = words = repeats = 0
        from statistics import median
        elapsed = []
        for i, (text, _) in enumerate(probes):
            pcm = noisy(clips[text], snr, seed=8100 + i)
            old = " ".join(decode("stop_assist", model, path, pcm))
            start = time.monotonic()
            for frame in frames(pcm):
                listener.feed_frame(frame)
            try:
                turn = outputs.get(timeout=20)
            except Empty:
                listener.interrupt()
                turn = ""
            if isinstance(turn, TimedTranscript):
                turn = turn.transcript
            if isinstance(turn, UnclearSpeech):
                repeats += 1
                print("Repeat requested", i, "uncertain ending" if turn.uncertain_ending else "unclear")
                turn = ""
            new = turn.text if isinstance(turn, SpeechTurn) else turn
            old_errors += edits(clean(text), clean(old))
            new_errors += edits(clean(text), clean(new))
            words += len(clean(text).split())
            elapsed.append(time.monotonic() - start)
            print(i, round(elapsed[-1], 2), old, "->", new, flush=True)
            assert outputs.empty()
            yield turn
        print("Median unpaced decode time (seconds)", round(median(elapsed), 3), flush=True)
        print("Word edits Vosk / hybrid / total words", old_errors, new_errors, words, flush=True)
        print("Repeat requests (counted as deletions)", repeats, flush=True)
    finally:
        listener.stop()


# Each row labels a whole itinerary. A blank label forbids a tour proposal.
# Comparisons stop before live grounding or the general dialogue fallback.
TOURS = [
    ("Please visit the door, then the screen and come back.", "go_door go_screen return_origin"),
    ("Head to the board and wave, then go to the bookshelf.", "go_board wave go_shelf"),
    ("Visit the door and the screen in any order.", "any go_door go_screen"),
    ("Go to the chair closest to the bookshelf, then the door.", "chair:near:shelf go_door"),
    ("Visit the window and the door and nod at each stop.", "go_windows nod go_door nod"),
    ("Go to the student desk nearest the door and then the board.", "desk:near:door go_board"),
    ("Actually, visit the screen then the door instead.", "go_screen go_door"),
    ("Visit the seat farthest from the board, then the bookshelf.", "chair:far:board go_shelf"),
    ("Don't go to the door and then the screen.", ""),
    ("Visit the screen but do not go to the door.", ""),
    ("If you went to the board and then to the door, what would happen?", ""),
    ("Go to the door and then the piano and come back.", ""),
]


def tour_signature(text):
    from core.classroom_tour import parse_tour
    result = parse_tour(text)
    if not result:
        return ""
    steps, policy = result
    labels = list(steps)
    for index, ref in policy.references:
        kind = "chair" if ref.chairs else "desk"
        relation = "far" if ref.farthest else "near"
        labels[index] = f"{kind}:{relation}:{ref.anchor or ref.description}"
    return ("any " if policy.flexible else "") + " ".join(labels)


def check_tours(snr):
    matched = missed = false_proposals = 0
    for i, (turn, (_, expected)) in enumerate(zip(audio_turns(snr, TOURS), TOURS, strict=True)):
        text = turn.text if isinstance(turn, SpeechTurn) else turn
        if not isinstance(text, str) or not text.strip():
            missed += 1
            continue
        actual = tour_signature(text)
        if actual == expected:
            matched += 1
        else:
            false_proposals += bool(actual)
            print("Mismatch", i, repr(actual), "expected", repr(expected))
    print("Tour intents", matched, "/", len(TOURS), "missed audio", missed,
          "incorrect tour proposals", false_proposals, "SNR", snr)
    if matched != len(TOURS):
        raise SystemExit(1)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--audio", action="store_true")
    parser.add_argument("--snr", type=float, help="Synthetic noise level as a signal-to-noise ratio in dB")
    parser.add_argument("--asr-only", action="store_true", help="Compare word edits without a language model")
    parser.add_argument("--tours", action="store_true", help="Synthetic audio through the multi-stop parser")
    args = parser.parse_args()
    if args.tours:
        return check_tours(args.snr)
    if args.asr_only:
        for _ in audio_turns(args.snr):
            pass
        return
    turns = audio_turns(args.snr) if args.audio or args.snr is not None else (q for q, _ in PROBES)
    correct = 0
    for i, (turn, (_, expected)) in enumerate(zip(turns, PROBES, strict=True)):
        if not turn:
            print("Missed turn", i, flush=True)
            continue
        try:
            result = interpret(turn)
        except DialogueError as error:
            print("No plan", i, error, flush=True)
            continue
        ok = " ".join(result.steps) == expected
        correct += ok
        print("Plan", i, ok, result.steps, result.confirm, result.response[:75], flush=True)
        if any(s.startswith(("go_", "face_")) for s in result.steps):
            assert result.confirm, "Inferred movement without confirmation"
    print("Matched", correct, "of", len(PROBES))
    if correct != len(PROBES):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
