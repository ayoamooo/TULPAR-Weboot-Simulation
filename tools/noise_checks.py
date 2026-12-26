"""Test if sustained noise causes a transcription. Uses local models, no microphone."""
import random
import sys
from array import array
from pathlib import Path
from queue import Queue
from threading import Event

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from core.classroom_plan import room_count_query
from core.experiment import frames
from core.free_speech import UnclearSpeech
from core.microphone import VoskMicrophone, resolve_vosk_model_path
from core.speech_timing import TimedTranscript
from core.voice_activity import SAMPLE_RATE


class TrackedJobs(Queue):
    """Expose worker idle state even when a rejected turn produces no callback."""
    def __init__(self):
        super().__init__(maxsize=1)
        self.idle = Event()

    def get(self, block=True, timeout=None):
        if block:
            self.idle.set()
        return super().get(block, timeout)

    def put_nowait(self, item):
        self.idle.clear()
        return super().put_nowait(item)


def main():
    from vosk import Model, SetLogLevel

    SetLogLevel(-1)
    model_path = resolve_vosk_model_path(None, ROOT)
    model = Model(str(model_path))
    turns, errors = [], []
    mic = VoskMicrophone(model_path, turns.append, errors.append, time_responses=True,
                         free_speech_root=ROOT, stop_assist=True, read_only_query=room_count_query)
    if not mic.second_pass:
        raise RuntimeError("Install the local Whisper Small model")
    jobs = TrackedJobs()
    mic.second_pass.pending = jobs
    mic.second_pass.start()
    try:
        if not jobs.idle.wait(45) or errors:
            raise RuntimeError("Whisper failed to start")
        total = 0
        for sigma in (0, 100, 500, 2000):
            opened = repeats = delivered = 0
            for seed in range(10):
                mic.prepare_decoder(model)
                rng = random.Random(seed)
                pcm = array("h", (round(rng.gauss(0, sigma)) for _ in range(SAMPLE_RATE)))
                turns.clear()
                active = False
                for frame in frames(pcm.tobytes()):
                    mic.feed_frame(frame)
                    active |= mic.voice_gate.active
                if not jobs.idle.wait(20) or errors or mic.voice_gate.active:
                    raise RuntimeError("Incomplete noise trial")
                opened += int(active)
                for turn in turns:
                    value = turn.transcript if isinstance(turn, TimedTranscript) else turn
                    if isinstance(value, UnclearSpeech):
                        repeats += 1
                    else:
                        delivered += 1
            total += delivered
            print("sigma", sigma, "gate opened", opened, "/ 10, retries", repeats,
                  "transcripts", delivered, flush=True)
        if total:
            raise SystemExit("Noise reached the command dispatcher input")
    finally:
        mic.stop()


if __name__ == "__main__":
    main()
