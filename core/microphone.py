"""Optional offline microphone transcription through a local Vosk model."""

from pathlib import Path
from queue import Empty, Full, Queue
from threading import Event, Thread
import json
import math

from core.command_policy import parse_spoken_command
from core.voice_activity import FRAME_BYTES, SAMPLE_RATE, VoiceActivityGate


DEFAULT_MODEL_RELATIVE_PATH = Path("voice-models") / "vosk-model-small-en-us-0.15"
MIN_WORD_CONFIDENCE = 0.70
# Secondary recogniser only has permission to stop the simulation. Distractors
# reduce forced matches when a phrase sounds similar to a stop request.
STOP_VOCAB = ("[unk]", "stop", "please stop", "stop right now", "emergency stop",
              "hold on", "pause", "nod", "wave", "look left", "look right",
              "go to the door", "go to the windows", "go to the board", "go to the screen",
              "do not move", "no", "never", "not", "do not stop", "don't stop", "start")


def rescue_stop(primary, secondary):
    """Reject ambiguous, negated and low-confidence secondary decodes."""
    words = set(primary.get("text", "").lower().split())
    if words.intersection({"never", "not", "don't", "dont", "without", "start", "if"}):
        return None
    text = secondary.get("text", "").strip()
    if text not in {"stop", "please stop", "stop right now", "emergency stop"}:
        return None
    if (average_word_confidence(secondary) or 0) < 0.80:
        return None
    return text


def average_word_confidence(result):
    """Return mean Vosk word confidence, or None when the result omits it."""
    words = result.get("result") if isinstance(result, dict) else None
    if not isinstance(words, list) or not words:
        return None
    confidences = [
        float(word["conf"])
        for word in words
        if isinstance(word, dict)
        and isinstance(word.get("conf"), (int, float))
        and math.isfinite(float(word["conf"]))
    ]
    if len(confidences) != len(words):
        return None
    return sum(confidences) / len(confidences)


def should_deliver_transcript(result, minimum_confidence=MIN_WORD_CONFIDENCE):
    """Reject low-confidence recognition except direct safety commands."""
    transcript = str(result.get("text", "")).strip() if isinstance(result, dict) else ""
    if not transcript:
        return False
    decision = parse_spoken_command(transcript)
    if decision.action in {"stop", "emergency_on"}:
        return True
    confidence = average_word_confidence(result)
    return confidence is not None and confidence >= minimum_confidence


def configure_vosk_recognizer(recognizer):
    """Enable the word-level confidence values used to reject noisy transcripts."""
    set_words = getattr(recognizer, "SetWords", None)
    if callable(set_words):
        set_words(True)
    return recognizer


def resolve_vosk_model_path(configured_path, project_root):
    """Use an explicit model path, or the local project model when configured implicitly."""
    if configured_path:
        return Path(configured_path).expanduser()
    bundled_model = Path(project_root) / DEFAULT_MODEL_RELATIVE_PATH
    return bundled_model if bundled_model.is_dir() else None


class VoskMicrophone:
    """Capture 16 kHz mono audio and deliver completed English utterances."""

    def __init__(
        self,
        model_path,
        on_transcript,
        on_error,
        vad_aggressiveness=3,
        on_utterance_quality=None,
        stop_assist=False,
    ):
        self.model_path = Path(model_path)
        self.on_transcript = on_transcript
        self.stop_assist = stop_assist
        self.stop_decoder = None
        self.on_error = on_error
        self.on_utterance_quality = on_utterance_quality
        self.vad_aggressiveness = vad_aggressiveness
        self._stop = Event()
        self._audio = Queue(maxsize=128)
        self._thread = None
        self._ready = Event()
        self._startup_error = None

    def start(self):
        if not self.model_path.is_dir():
            raise FileNotFoundError(f"Vosk model directory not found: {self.model_path}")
        if self._thread and self._thread.is_alive():
            return
        self._stop.clear()
        self._ready.clear()
        self._startup_error = None
        self._thread = Thread(target=self._listen, name="tulpar-microphone", daemon=True)
        self._thread.start()
        if not self._ready.wait(timeout=30.0):
            self._stop.set()
            self._thread.join(timeout=1.0)
            raise RuntimeError("Microphone startup timed out before audio capture became ready.")
        if self._startup_error:
            raise RuntimeError(self._startup_error)

    def stop(self):
        self._stop.set()
        if self._thread and self._thread.is_alive():
            self._thread.join(timeout=1.0)

    def _audio_callback(self, indata, frames, timing, status):
        if status:
            self.on_error(f"Audio input status: {status}")
        block = bytes(indata)
        try:
            self._audio.put_nowait(block)
        except Full:
            try:
                self._audio.get_nowait()
                self._audio.put_nowait(block)
            except (Empty, Full):
                pass

    def _handle_result(self, result):
        """Deliver an accepted phrase and report confidence without its content."""
        transcript = str(result.get("text", "")).strip()
        if not transcript:
            return
        confidence = average_word_confidence(result)
        accepted = should_deliver_transcript(result)
        if self.on_utterance_quality:
            self.on_utterance_quality(confidence, accepted)
        if accepted:
            if parse_spoken_command(transcript).action in {"stop", "emergency_on"}:
                self.safety_triggered = True
            self.on_transcript(transcript)

    def prepare_decoder(self, model):
        """Initialise the same streaming path for live input and synthetic PCM."""
        import webrtcvad
        from vosk import KaldiRecognizer

        self.recognizer = configure_vosk_recognizer(KaldiRecognizer(model, SAMPLE_RATE))
        if self.stop_assist:
            self.stop_decoder = configure_vosk_recognizer(
                KaldiRecognizer(model, SAMPLE_RATE, json.dumps(STOP_VOCAB)))
        self.voice_gate = VoiceActivityGate(webrtcvad.Vad(self.vad_aggressiveness))
        self.safety_triggered = False

    def _finish_segment(self):
        primary = json.loads(self.recognizer.Result())
        if self.stop_decoder is not None:
            candidate = json.loads(self.stop_decoder.FinalResult())
            self.stop_decoder.Reset()
            action = parse_spoken_command(primary.get("text", "")).action
            if action not in {"stop", "emergency_on"}:
                rescued = rescue_stop(primary, candidate)
                if rescued:
                    self.safety_triggered = True
                    self.on_transcript(rescued)
                    return
        self._handle_result(primary)

    def feed_frame(self, frame):
        update = self.voice_gate.process(frame)
        if update.started:
            self.safety_triggered = False
        for audio in update.frames:
            if self.safety_triggered:
                break
            if self.stop_decoder is not None:
                self.stop_decoder.AcceptWaveform(audio)
            if self.recognizer.AcceptWaveform(audio):
                self._finish_segment()
                continue
            partial = json.loads(self.recognizer.PartialResult()).get("partial", "").strip()
            if partial and parse_spoken_command(partial).action in {"stop", "emergency_on"}:
                # A second fragment of this utterance must not restart motion.
                self.safety_triggered = True
                self.on_transcript(partial)
        if update.ended:
            if not self.safety_triggered:
                self._finish_segment()
            if self.safety_triggered:
                # Reset alone can carry the tail of an interrupted "stop" into
                # the next turn. Flush it without dispatching another command.
                self.recognizer.FinalResult()
                if self.stop_decoder is not None:
                    self.stop_decoder.Reset()
            self.recognizer.Reset()

    def _listen(self):
        try:
            import sounddevice as sd
            from vosk import Model, SetLogLevel

            SetLogLevel(-1)
            self.prepare_decoder(Model(str(self.model_path)))
            with sd.RawInputStream(
                samplerate=SAMPLE_RATE,
                blocksize=FRAME_BYTES // 2,
                dtype="int16",
                channels=1,
                callback=self._audio_callback,
            ):
                self._ready.set()
                while not self._stop.is_set():
                    try:
                        block = self._audio.get(timeout=0.2)
                    except Empty:
                        continue
                    for offset in range(0, len(block) - FRAME_BYTES + 1, FRAME_BYTES):
                        self.feed_frame(block[offset:offset + FRAME_BYTES])
        except Exception as error:
            if not self._stop.is_set():
                if not self._ready.is_set():
                    self._startup_error = f"Microphone input could not start: {error}"
                    self._ready.set()
                else:
                    self.on_error(f"Microphone input stopped: {error}")
