"""Optional, offline second pass for complete classroom utterances."""
from dataclasses import dataclass
import os
from pathlib import Path
from queue import Empty, Full, Queue
import re
import sys
from threading import Lock, Thread, current_thread
from time import monotonic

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


def complete_model(path):
    assets = ("model.bin", "tokenizer.json", "config.json", "vocabulary.txt")
    return all((path / name).is_file() and (path / name).stat().st_size > 0 for name in assets)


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
    return next((p for p in candidates if complete_model(p)), None)


def short_model_path(root):
    """An explicit model override always wins. The fast path is entirely local."""
    if os.environ.get("TULPAR_WHISPER_MODEL"):
        return None
    path = Path(root) / "voice-models/whisper-base.en"
    if complete_model(path):
        return path
    return None


def short_utterance(pcm, alternative):
    """Bound both duration (including VAD padding) and transcript complexity."""
    if 0 < len(pcm) <= 3 * 16000 * 2 and len(alternative.split()) <= 6:
        return True
    # A recognition error in a single noun must not force a fast question
    # into the long decoder. This is only a scheduling decision. Both models
    # receive the full audio, and the same safety checks apply to the result.
    if 0 < len(pcm) <= 6 * 16000 * 2:
        tokens = alternative.casefold().split()
        if len(tokens) > 16 or {"then", "and", "after", "before", "instead"}.intersection(tokens):
            return False
        return bool({"what", "where", "when", "who", "how", "why", "which", "count"}.intersection(tokens))
    return False


def decoder_threads():
    """Leave room for Webots and the other decoder on small machines."""
    cpu = os.cpu_count() or 2
    limit = max(1, min(4, cpu // 2))
    raw = os.environ.get("TULPAR_ASR_THREADS", "").strip()
    return min(limit, int(raw)) if re.fullmatch("[1-4]", raw) else limit


def load_model(root, path):
    runtime = Path(root) / "voice-models/whisper-runtime"
    if runtime.is_dir() and str(runtime) not in sys.path:
        sys.path.append(str(runtime))
    from faster_whisper import WhisperModel
    return WhisperModel(str(path), device="cpu", compute_type="int8", cpu_threads=decoder_threads(),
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
    """One bounded queue per decoder. An obsolete long turn cannot block a short one."""
    def __init__(self, root, path, deliver, error, *, short_path=None):
        self.root, self.path = root, path
        self.short_path = short_path
        self.deliver, self.error = deliver, error
        self.lock = Lock()
        self.generation = 0
        self.pending = Queue(maxsize=1)
        self.brief = Queue(maxsize=1)
        self.replaced = 0
        self.ready = self.closed = False
        self.worker = self.short_worker = None

    def start(self):
        with self.lock:
            if self.closed or self.worker is not None:
                return
            self.worker = Thread(target=self.run, name="tulpar-whisper", daemon=True)
            self.worker.start()

    def wait_for_shutdown(self, timeout):
        """Share one deadline across the two native decoders."""
        deadline = monotonic() + timeout
        for worker in (self.worker, self.short_worker):
            if worker is not None and worker is not current_thread():
                worker.join(max(0., deadline - monotonic()))

    def invalidate(self, close=False):
        with self.lock:
            self.generation += 1
            if self.closed:
                return
            for queue in (self.pending, self.brief):
                try:
                    queue.get_nowait()
                except Empty:
                    pass
                if close:
                    queue.put_nowait(None)
            if close:
                self.closed = True
                self.ready = False

    def submit(self, generation, audio, alternative, timestamps=None, *, strong=False):
        with self.lock:
            if not self.ready or self.closed or generation != self.generation:
                return False
            queue = self.brief if self.short_path and short_utterance(audio, alternative) else self.pending
            job = (generation, audio, alternative, timestamps, strong)
            try:
                queue.put_nowait(job)
            except Full:
                try:
                    queue.get_nowait()
                    self.replaced += 1
                except Empty:
                    pass
                queue.put_nowait(job)
            return True

    def _publish(self, job, decoded, decoder):
        generation, _, alternative, timestamps, strong = job
        result = reconcile(decoded, alternative, strong=strong)
        if result is None and timestamps is not None and len(alternative.split()) >= 2:
            result = UnclearSpeech.from_decodes(decoded, alternative)
        with self.lock:
            if not self.closed and generation == self.generation and result:
                self.deliver(timed(result, timestamps, decoder))

    def _brief_loop(self, model):
        while (job := self.brief.get()) is not None:
            try:
                decoded = transcribe(model, job[1], job[2])
            except Exception:
                # Disable the failed lane, preserving the newest complete turn
                # even if the failed decode was already superseded.
                with self.lock:
                    if self.closed:
                        return
                    self.short_path = None
                    try:
                        job = self.brief.get_nowait()
                    except Empty:
                        pass
                self.error("Short speech recognition failed. Retrying with the main local recogniser.")
                self.submit(*job[:4], strong=job[4])
                return
            self._publish(job, decoded, "whisper_base")
            del decoded, job

    def run(self):
        try:
            model = load_model(self.root, self.path)
            if self.closed:
                return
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
                if short is not None:
                    self.short_worker = Thread(target=self._brief_loop, args=(short,),
                                               name="tulpar-short", daemon=True)
                    self.short_worker.start()
                self.ready = True
            while True:
                job = self.pending.get()
                if job is None:
                    break
                if self.short_path and short_utterance(job[1], job[2]):
                    self.submit(*job[:4], strong=job[4])
                else:
                    self._publish(job, transcribe(model, job[1], job[2]), "whisper")
                del job
        except Exception:
            if not self.closed:
                self.invalidate(close=True)
                self.error("Local Whisper unavailable. Continuing with Vosk.")
        finally:
            self.invalidate(close=True)
