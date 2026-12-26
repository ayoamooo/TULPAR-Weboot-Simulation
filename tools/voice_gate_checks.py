"""Reproduce onset detection on short, quiet and noisy synthetic English."""
from array import array
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from core.experiment import frames, synthesise
from core.speech_robustness import noisy
from core.microphone import make_voice_gate

PHRASES = ("Stop", "Yes", "Wait", "Wave", "Hey robot", "Look right", "What is gravity?",
           "Could you turn toward the board?", "Could you give me an example?")


def detected(pcm, *, interactive):
    gate = make_voice_gate(3, interactive=interactive, second_pass=interactive)
    return any(gate.process(frame).started for frame in frames(pcm))


def main():
    for rate in (0, 4, -3):
        voice, clips = synthesise(PHRASES, rate=rate)
        print(voice, "SAPI rate", rate)
        for gain, snr in ((1, None), (.12, None), (.20, 12)):
            misses = [[], []]
            for i, phrase in enumerate(PHRASES):
                audio = array("h", (round(gain * sample) for sample in array("h", clips[phrase])))
                pcm = noisy(audio.tobytes(), snr, seed=42 + i)
                for mode in (False, True):
                    if not detected(pcm, interactive=mode):
                        misses[mode].append(phrase)
            print("gain", gain, "SNR", snr, "baseline misses", misses[0],
                  "Aktobe misses", misses[1])


if __name__ == "__main__":
    main()
