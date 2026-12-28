"""One-shot local dialogue preload for the interactive classroom launcher."""

from time import monotonic, sleep

from core.dialogue import warm_local_dialogue


def preload():
    # Ollama may have been started in the same launch. Retry only while the
    # service is starting, never restart a slow load that has timed out.
    deadline = monotonic() + 4
    while not warm_local_dialogue():
        if monotonic() >= deadline:
            return False
        sleep(.4)
    return True


if __name__ == "__main__":
    raise SystemExit(0 if preload() else 1)
