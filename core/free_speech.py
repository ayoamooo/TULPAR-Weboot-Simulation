"""Optional, offline second pass for complete classroom utterances."""
from dataclasses import dataclass
import os
from pathlib import Path
from queue import Empty, Full, Queue
import re
import sys
from threading import Lock, Thread

from core.speech_timing import timed
from core.command_policy import (
    RESUMPTIONS, is_affirmative, parse_spoken_command, speech_followup, strip_conversation_wake_word,
)


@dataclass(frozen=True)
class SpeechTurn:
    text: str
    alternative: str = ""


@dataclass(frozen=True)
class UnclearSpeech:
    """The recogniser heard a turn and could not safely resolve it."""
    addressed: bool = False
    uncertain_ending: bool = False
    gesture_conflict: bool = False
    uncertain_gesture: bool = False

    @classmethod
    def from_decodes(cls, *decodes, uncertain_ending=False):
        # Never carry speech content or a partial address across turns.
        words = [set(re.findall("[a-z]+", s.lower())) for s in decodes]
        conflict = (len(words) == 2 and "nod" in words[0] and "not" not in words[0]
                    and "not" in words[1] and "nod" not in words[1])
        return cls(addressed=any(bool(strip_conversation_wake_word(s)) for s in decodes),
                   uncertain_ending=uncertain_ending, gesture_conflict=conflict)


def unresolved_request(text):
    """A high acoustic score alone cannot resolve an indirect action request."""
    from core.classroom_plan import REQUEST, clean, conversation_question, direct_plan
    from core.classroom_tour import parse_tour
    phrase = clean(strip_conversation_wake_word(text) or text)
    return bool(REQUEST.match(phrase).end() and not conversation_question(phrase)
                and not direct_plan(phrase) and parse_tour(phrase) is None)


def model_path(root):
    configured = os.environ.get("TULPAR_WHISPER_MODEL")
    if configured:
        candidates = [Path(configured).expanduser()]
    else:
        cache = Path.home() / ".cache/huggingface/hub/models--Systran--faster-whisper-small"
        candidates = [Path(root) / "voice-models/whisper-small"]
        if (cache / "refs/main").is_file():
            revision = (cache / "refs/main").read_text(encoding="ascii").strip()
            if re.fullmatch("[0-9a-f]{40}", revision):
                candidates.append(cache / "snapshots" / revision)
    return next((p for p in candidates if all((p / name).is_file()
                 for name in ("model.bin", "tokenizer.json", "config.json", "vocabulary.txt"))), None)


def short_model_path(root):
    """An explicit model override always wins. The fast path is entirely local."""
    if os.environ.get("TULPAR_WHISPER_MODEL"):
        return None
    path = Path(root) / "voice-models/whisper-base.en"
    if all((path / name).is_file() for name in ("model.bin", "tokenizer.json", "config.json", "vocabulary.txt")):
        return path
    return None


def short_utterance(pcm, alternative):
    """Bound both duration (including VAD padding) and transcript complexity."""
    if 0 < len(pcm) <= 3 * 16000 * 2 and len(alternative.split()) <= 6:
        return True
    # A greeting and a polite preamble can triple a simple question's
    # duration. Use its grammatical tail to choose the decoder only. Both
    # decoders still receive the entire utterance, including any negation.
    if 0 < len(pcm) <= 6 * 16000 * 2:
        from core.classroom_plan import room_count_query
        tail = re.search(r"\b(?:how many|count)\b.*", alternative.lower())
        return bool(tail and room_count_query(tail[0].replace(" or in ", " in ")))
    return False


def load_model(root, path):
    runtime = Path(root) / "voice-models/whisper-runtime"
    if runtime.is_dir() and str(runtime) not in sys.path:
        sys.path.append(str(runtime))
    from faster_whisper import WhisperModel
    return WhisperModel(str(path), device="cpu", compute_type="int8", cpu_threads=4,
                        local_files_only=True)


def spatial_vocabulary(first_pass):
    """Bias ambiguous nouns only when both a relation and a landmark were heard."""
    words = set(re.findall("[a-z]+", first_pass.lower()))
    objects = ("chair", "seat", "desk", "board", "bookshelf", "screen", "door", "window")
    if words.intersection({"nearest", "closest", "farthest", "furthest"}) and words.intersection(objects):
        return ", ".join(objects)
    return None


def transcribe(model, pcm, first_pass=""):
    import numpy as np
    samples = np.frombuffer(pcm, dtype="<i2").astype(np.float32) / 32768
    segments, _ = model.transcribe(samples, language="en", beam_size=1,
                                   hotwords=spatial_vocabulary(first_pass),
                                   condition_on_previous_text=False, without_timestamps=True)
    segments = list(segments)
    if not segments or any(s.avg_logprob < -0.85 or s.no_speech_prob > .65
                           or s.compression_ratio > 2.4 for s in segments):
        return ""
    return " ".join(" ".join(s.text for s in segments).split())[:501]


def reconcile(text, alternative, *, strong=False):
    """A delayed decode must never confirm, unlock, resume or drop a negation."""
    def words(value):
        return re.findall(r"[a-z0-9']+", value.lower().replace("’", "'"))

    tokens = words(text)
    if not tokens or len(text) > 500:
        return None
    primary = " ".join(tokens)
    action = parse_spoken_command(primary).action
    if action in {"stop", "emergency_on"}:
        return primary
    addressed = strip_conversation_wake_word(primary) or primary
    if (action in {"emergency_off", "mode_tabletop", "mode_floor", "approach_operator"}
            or is_affirmative(addressed) or addressed in RESUMPTIONS):
        return None
    if len(tokens) < 3 and not (
        action in {"greet", "nod", "shake", "emotion"} or action.startswith(("wave_", "look_"))
        or (alternative and speech_followup(primary))
    ):
        return None
    negatives = {"not", "never", "don't", "dont", "without", "stop", "cancel", "avoid"}
    other = words(alternative)
    if negatives.intersection(other) and not negatives.intersection(tokens):
        return None
    # Two recognisers can confidently disagree on the final noun. Keep the
    # model from improvising an action out of two otherwise identical requests.
    if (strong and len(tokens) >= 4 and other[:-1] == tokens[:-1] and other[-1] != tokens[-1]
            and unresolved_request(primary) and unresolved_request(alternative)):
        return UnclearSpeech.from_decodes(text, alternative, uncertain_ending=True)
    return SpeechTurn(text, alternative if other != tokens else "")


class SecondPass:
    """One worker, one pending utterance. A new turn invalidates older audio."""
    def __init__(self, root, path, deliver, error, *, short_path=None):
        self.root, self.path = root, path
        self.short_path = short_path
        self.deliver, self.error = deliver, error
        self.lock = Lock()
        self.generation = 0
        self.pending = Queue(maxsize=1)
        self.ready = self.closed = False

    def start(self):
        Thread(target=self.run, name="tulpar-whisper", daemon=True).start()

    def invalidate(self, close=False):
        with self.lock:
            self.generation += 1
            if self.closed:
                return
            try:
                self.pending.get_nowait()
            except Empty:
                pass
            if close:
                self.closed = True
                self.ready = False
                self.pending.put_nowait(None)

    def submit(self, generation, audio, alternative, timestamps=None, *, strong=False):
        with self.lock:
            if self.ready and not self.closed and generation == self.generation:
                try:
                    self.pending.put_nowait((generation, audio, alternative, timestamps, strong))
                except Full:
                    pass

    def run(self):
        try:
            model = load_model(self.root, self.path)
            short = None
            if self.short_path:
                try:
                    short = load_model(self.root, self.short_path)
                except Exception:
                    self.short_path = None
                    self.error("Short speech model unavailable. Using the main local recogniser.")
            with self.lock:
                if self.closed:
                    return
                self.ready = True
            while True:
                job = self.pending.get()
                if job is None:
                    break
                generation, audio, alternative, timestamps, strong = job
                fast = short is not None and short_utterance(audio, alternative)
                try:
                    decoded = transcribe(short if fast else model, audio, alternative)
                except Exception:
                    if not fast:
                        raise
                    short = self.short_path = None
                    fast = False
                    self.error("Short speech recognition failed. Retrying with the main local recogniser.")
                    decoded = transcribe(model, audio, alternative)
                result = reconcile(decoded, alternative, strong=strong)
                # Request a repeat only with evidence that Vosk also heard
                # words. Never fall back to a guessed action from a weak decode.
                if result is None and timestamps is not None and len(alternative.split()) >= 2:
                    result = UnclearSpeech.from_decodes(decoded, alternative)
                del audio, job, alternative, decoded
                with self.lock:
                    if not self.closed and generation == self.generation and result:
                        self.deliver(timed(result, timestamps, "whisper_base" if fast else "whisper"))
                del result
        except Exception:
            self.invalidate(close=True)
            self.error("Local Whisper unavailable. Continuing with Vosk.")
