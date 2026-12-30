"""Warm local model timings for fixed synthetic requests, excluding audio and Webots."""
import statistics
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from core.classroom import Request
from core.dialogue import DialogueError
from tools.free_speech_checks import PROBES

STATE = "Floor mode. No prior target."


def main():
    Request(0, "Hello, how are you?", (), STATE).run()
    elapsed, matches = [], 0
    for index in (0, 1, 2, 3, 5, 6, 8, 9, 10, 11, 16, 17):
        text, expected = PROBES[index]
        start = time.perf_counter()
        try:
            result = Request(0, text, (), STATE).run()
        except DialogueError:
            result = None
        elapsed.append(time.perf_counter() - start)
        ok = result is not None and " ".join(result.steps) == expected
        matches += ok
        print(index, round(elapsed[-1], 3), ok, result.steps if result else "error",
              result.response[:100] if result else "", flush=True)
    print("Matched", matches, "of", len(elapsed), "median seconds", round(statistics.median(elapsed), 3),
          "max", round(max(elapsed), 3))


if __name__ == "__main__":
    main()
