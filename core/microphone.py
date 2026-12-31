"""Optional offline microphone transcription through a local Vosk model."""

from collections import deque
from pathlib import Path
from queue import Empty, Full, Queue
from threading import Event, Thread, current_thread
from time import monotonic
import json
import math

from core.command_policy import RESUMPTIONS, is_affirmative, parse_spoken_command, strip_conversation_wake_word
from core.speech_timing import AddressCue, timed
from core.voice_activity import FRAME_BYTES, SAMPLE_RATE, VoiceActivityGate
from core.voice_health import InputMeter


DEFAULT_MODEL_RELATIVE_PATH = Path("voice-models") / "vosk-model-small-en-us-0.15"
MIN_WORD_CONFIDENCE = 0.70
STOP_VETO = frozenset({"never", "not", "don't", "dont", "without", "start", "if"})
# Secondary recogniser only has permission to stop the simulation. Distractors
# reduce forced matches when a phrase sounds similar to a stop request.
STOP_VOCAB = ("[unk]", "stop", "please stop", "stop right now", "emergency stop",
              "hold on", "pause", "nod", "wave", "look left", "look right",
              "go to the door", "go to the windows", "go to the board", "go to the screen",
              "do not move", "no", "never", "not", "do not stop", "don't stop", "start")


def make_voice_gate(aggressiveness, *, interactive, second_pass):
    import webrtcvad

    mode = min(2, aggressiveness) if interactive else aggressiveness
    return VoiceActivityGate(
        webrtcvad.Vad(mode),
        activation_speech_frames=8 if interactive else 12,
        query_silence_frames=14 if interactive and second_pass else 20,
        release_silence_frames=(29 if interactive else 36) if second_pass else 24,
    )


def rescue_stop(primary, secondary):
    """Reject ambiguous, negated and low-confidence secondary decodes."""
    words = set(primary.get("text", "").lower().split())
    if words.intersection(STOP_VETO):
        return None
    text = secondary.get("text", "").strip()
    if text not in {"stop", "please stop", "stop right now", "emergency stop"}:
        return None
    if (average_word_confidence(secondary) or 0) < 0.80:
        return None
    return text


def possible_gesture_conflict(word, candidate):
    """A constrained recogniser can veto a guess. It cannot issue a gesture.

    Keep a separate check for short, similar-sounding words in steady noise.
    Explicit controls, refusals and valid primary commands always win.
    """
    if (not 3 <= len(word) <= 8 or not word.isalpha() or not candidate.isalpha()
            or word == candidate or word[:2] != candidate[:2]
            or word in STOP_VETO or word in RESUMPTIONS or word in {"wait", "pause", "pass"}
            or is_affirmative(word)):
        return False
    return (parse_spoken_command(word).action == "conversation"
            and parse_spoken_command(candidate).action in {"greet", "nod", "shake"})


def elevated_noise_floor(audio):
    """Estimate sustained noise from quiet frames, excluding digital padding.

    Only selects a second opinion. This is neither a voice detector nor an
    absolute SNR measurement. A quiet tenth percentile at least 18 dB below
    mean frame power keeps clean utterances on the normal shortcut.
    """
    pcm = memoryview(audio)
    powers = []
    for offset in range(0, len(pcm) - FRAME_BYTES + 1, FRAME_BYTES):
        frame = pcm[offset:offset + FRAME_BYTES].cast("h")
        power = sum(v * v for v in frame)
        if power:
            powers.append(power)
    if len(powers) < 10:
        return False
    powers.sort()
    return powers[len(powers) // 10] * 64 * len(powers) > sum(powers)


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
        free_speech_root=None,
        time_responses=False,
        read_only_query=None,
        on_address=None,
    ):
        self.on_address = on_address
        self.address_sent = False
        self.time_responses = time_responses
        self.read_only_query = read_only_query
        self.last_voiced_at = None
        self.endpoint_at = None
        self.model_path = Path(model_path)
        self.on_transcript = on_transcript
        self.stop_assist = stop_assist
        self.stop_decoder = None
        self.noise = self.stop_frames = self.raw_safety = None
        self.second_pass = None
        self.turn_audio = None
        self.fragments = []
        if free_speech_root:
            from core.free_speech import SecondPass, model_path as whisper_path, short_model_path
            try:
                path = whisper_path(free_speech_root)
                if path:
                    self.second_pass = SecondPass(
                        free_speech_root, path, on_transcript, on_error,
                        short_path=short_model_path(free_speech_root) if time_responses else None,
                    )
            except OSError:
                on_error("Whisper model is unavailable. Continuing with Vosk.")
        self.on_error = on_error
        self.on_utterance_quality = on_utterance_quality
        self.vad_aggressiveness = vad_aggressiveness
        self._stop = Event()
        self._audio = Queue(maxsize=128)
        self._capture_epoch = self._decode_epoch = 0
        self.meter = InputMeter()
        self._recovering = False
        self._thread = None
        self._ready = Event()
        self._startup_error = None
        self.connection = "off"
        self.live_since = None
        self._background = False

    @property
    def recovering(self):
        return self._recovering

    def begin(self, *, background=True):
        """Open capture on its own thread. Webots remains responsive during model loading."""
        if not self.model_path.is_dir():
            raise FileNotFoundError(f"Vosk model directory not found: {self.model_path}")
        if self._thread and self._thread.is_alive():
            return
        self._background = background
        self._stop.clear()
        self._ready.clear()
        self._startup_error = None
        self.connection = "starting"
        self._thread = Thread(target=self._listen, name="tulpar-microphone", daemon=True)
        self._thread.start()

    def start(self):
        """Synchronous setup for the controlled lab and explicit device tests."""
        self.begin(background=False)
        if not self._ready.wait(timeout=30.0):
            self.stop()
            raise RuntimeError("Microphone startup timed out before audio capture became ready.")
        if self._startup_error:
            self.stop()
            raise RuntimeError(self._startup_error)

    def interrupt(self):
        if self.second_pass:
            self.second_pass.invalidate()

    def stop(self):
        deadline = monotonic() + 1.
        self._stop.set()
        self.connection = "off"
        self.live_since = None
        if self.second_pass:
            self.second_pass.invalidate(close=True)
        if self._thread and self._thread is not current_thread():
            self._thread.join(timeout=max(0., deadline - monotonic()))
        if self.second_pass:
            self.second_pass.wait_for_shutdown(max(0., deadline - monotonic()))
        if not self._thread or not self._thread.is_alive():
            self._discard_buffers()

    def _discard_buffers(self):
        self.fragments.clear()
        self.turn_audio = None
        if self.stop_frames is not None:
            self.stop_frames.clear()
        while True:
            try:
                self._audio.get_nowait()
            except Empty:
                return

    def current_capture(self, timestamp):
        """An utterance captured before a device reset cannot start a new action."""
        return (self.connection == "ready" and self.live_since is not None
                and timestamp >= self.live_since)

    def _audio_callback(self, indata, frames, timing, status):
        if status:
            self.on_error(f"Audio input status: {status}")
        if getattr(status, "input_overflow", False) or self._audio.full():
            # A gap could lose "don't" but retain "go". Drop the stale
            # backlog rather than splicing together unrelated frames.
            self._capture_epoch += 1
            try:
                while True:
                    self._audio.get_nowait()
            except Empty:
                pass
            if not status:
                self.on_error("Microphone input overrun. Waiting for a fresh utterance.")
        try:
            self._audio.put_nowait((bytes(indata), monotonic(), self._capture_epoch))
        except Full:
            self._capture_epoch += 1

    def _recover_capture(self, epoch):
        self._decode_epoch = epoch
        self.interrupt()
        for decoder in (self.recognizer, self.stop_decoder, self.raw_safety):
            if decoder is not None:
                decoder.Reset()
        self.fragments.clear()
        self.turn_audio = None
        self.safety_triggered = False
        self._recovering = True
        self._quiet_frames = 0
        self.voice_gate = make_voice_gate(
            self.vad_aggressiveness, interactive=self.time_responses, second_pass=bool(self.second_pass))
        if self.stop_frames is not None:
            self.stop_frames.clear()

    def timestamps(self):
        if self.time_responses and self.last_voiced_at is not None:
            return self.last_voiced_at, self.endpoint_at
        return None

    def deliver(self, transcript):
        if self._recovering and (not isinstance(transcript, str) or
                parse_spoken_command(transcript).action not in {"stop", "emergency_on"}):
            return
        self.on_transcript(timed(transcript, self.timestamps(), "vosk"))

    def _handle_result(self, result):
        """Deliver an accepted phrase and report confidence without its content."""
        transcript = str(result.get("text", "")).strip()
        if not transcript:
            return
        confidence = average_word_confidence(result)
        accepted = should_deliver_transcript(result)
        if self.on_utterance_quality:
            self.on_utterance_quality(confidence, accepted)
        if (not accepted and self.time_responses and self.endpoint_at is not None
                and len(transcript.split()) >= 2):
            from core.free_speech import UnclearSpeech
            self.deliver(UnclearSpeech.from_decodes(transcript))
        if accepted:
            if parse_spoken_command(transcript).action in {"stop", "emergency_on"}:
                self.safety_triggered = True
            self.deliver(transcript)

    def prepare_decoder(self, model):
        """Initialise the same streaming path for live input and synthetic PCM."""
        from vosk import KaldiRecognizer

        self.recognizer = configure_vosk_recognizer(KaldiRecognizer(model, SAMPLE_RATE))
        if self.stop_assist:
            self.stop_decoder = configure_vosk_recognizer(
                KaldiRecognizer(model, SAMPLE_RATE, json.dumps(STOP_VOCAB)))
        self.voice_gate = make_voice_gate(
            self.vad_aggressiveness, interactive=self.time_responses, second_pass=bool(self.second_pass),
        )
        if self.time_responses:
            try:
                from core.voice_noise import StationaryNoise
                self.noise = StationaryNoise()
            except ImportError:
                # The Vosk-only install has no NumPy dependency.
                self.noise = None
            if self.noise and self.stop_decoder is not None:
                self.stop_frames = deque(maxlen=self.voice_gate.pre_roll_frames)
                self.raw_safety = KaldiRecognizer(model, SAMPLE_RATE)
        self.safety_triggered = False

    def _finish_segment(self):
        primary = json.loads(self.recognizer.Result())
        if self.raw_safety is not None:
            self.raw_safety.Reset()
        if self.stop_decoder is not None:
            candidate = json.loads(self.stop_decoder.FinalResult())
            self.stop_decoder.Reset()
            action = parse_spoken_command(primary.get("text", "")).action
            if action not in {"stop", "emergency_on"}:
                rescued = rescue_stop(primary, candidate)
                if rescued:
                    self.safety_triggered = True
                    self.deliver(rescued)
                    return
                if (self.time_responses and self.turn_audio is not None
                        and self.noise and self.noise.floor and possible_gesture_conflict(
                            primary.get("text", "").strip(), candidate.get("text", "").strip())):
                    primary["gesture_uncertain"] = True
        if (self.turn_audio is not None and
                parse_spoken_command(primary.get("text", "")).action not in {"stop", "emergency_on"}):
            if not self.turn_overflow and primary.get("text"):
                self.fragments.append(primary)
            return
        self._handle_result(primary)

    def _read_only_transcript(self, result):
        if not self.read_only_query or not should_deliver_transcript(result):
            return None
        text = result["text"]
        if self.read_only_query(text):
            return text
        # On a count question Vosk can hear "are in" as "or in". Correct
        # only that low-confidence connector and revalidate the whole result.
        words = result.get("result", [])
        tokens = text.split()
        if len(words) != len(tokens):
            return None
        for index, token in enumerate(tokens[:-1]):
            if token == "or" and tokens[index + 1] == "in" and words[index]["conf"] < .65:
                candidate = " ".join(tokens[:index] + tokens[index + 1:])
                if self.read_only_query(candidate):
                    return candidate
        return None

    def _finish_turn(self, *, read_only_end=False):
        audio, self.turn_audio = self.turn_audio, None
        fragments, self.fragments = self.fragments, []
        if audio is None or self.safety_triggered or self.turn_overflow:
            return
        if self.turn_generation != self.second_pass.generation:
            return
        if self._recovering:
            return
        if len(fragments) == 1 and fragments[0].get("gesture_uncertain"):
            # Never redirect a longer sentence based on a tentative fragment.
            # Drop both hypotheses and ask for a new, complete utterance.
            from core.free_speech import UnclearSpeech
            self.deliver(UnclearSpeech(uncertain_gesture=True))
            return
        primary = {
            "text": " ".join(item["text"] for item in fragments),
            "result": [word for item in fragments for word in item.get("result", [])],
        }
        if read_only_end:
            from core.free_speech import SpeechTurn, UnclearSpeech
            query = self._read_only_transcript(primary) if len(fragments) == 1 else None
            if query:
                self.deliver(SpeechTurn(query))
            elif primary["text"]:
                # A revision of the partial hypothesis must never turn the
                # shortened window into a route, a gesture or a confirmation.
                self.deliver(UnclearSpeech.from_decodes(primary["text"]))
            return
        # Short control responses keep their original confidence gate. Longer
        # sentences are decoded as one unit even if Vosk emitted partial finals.
        if (len(primary["text"].split()) <= 3 and len(audio) <= SAMPLE_RATE * 2 * 3
                and should_deliver_transcript(primary)):
            self._handle_result(primary)
        elif self.second_pass.ready:
            # A complete map query has no action side effects. The dispatcher
            # rechecks the whole phrase and echo guard before answering it.
            if len(fragments) == 1 and (query := self._read_only_transcript(primary)):
                from core.free_speech import SpeechTurn
                self.deliver(SpeechTurn(query))
                return
            # A single uninterrupted turn with a strong score on *every*
            # word rarely benefits from decoding the entire recording twice.
            # Still send it through semantic planning and the same safety gate.
            words = primary["result"]
            strong = (len(fragments) == 1 and len(words) == len(primary["text"].split()) > 3
                      and all(isinstance(w, dict) and isinstance(w.get("conf"), (float, int))
                              and .95 <= w["conf"] <= 1 for w in words))
            if strong:
                from core.free_speech import reconcile, unresolved_request
                recheck = elevated_noise_floor(audio) and unresolved_request(primary["text"])
                turn = None if recheck else reconcile(primary["text"], "")
                if turn:
                    if self.on_utterance_quality:
                        self.on_utterance_quality(average_word_confidence(primary), True)
                    self.deliver(turn)
                    return
            args = (self.turn_generation, bytes(audio), primary["text"])
            if self.time_responses or strong:
                self.second_pass.submit(*args, timestamps=self.timestamps(), strong=strong)
            else:
                self.second_pass.submit(*args)
        else:
            self._handle_result(primary)

    def feed_frame(self, frame, captured_at=None):
        if captured_at is None:
            captured_at = monotonic()
        if self.stop_frames is not None:
            self.stop_frames.append(frame)
        if self.noise:
            frame = self.noise.process(frame)
        update = self.voice_gate.process(frame)
        if self._recovering:
            self._quiet_frames = 0 if self.voice_gate.last_frame_voiced else self._quiet_frames + 1
        if update.started:
            self.address_sent = False
            self.endpoint_at = None
            self.last_voiced_at = None
        if update.voiced:
            self.last_voiced_at = captured_at
        if update.ended:
            self.endpoint_at = captured_at
        if update.started:
            self.safety_triggered = False
            if self.second_pass:
                self.interrupt()
                self.turn_generation = self.second_pass.generation
                self.turn_audio = bytearray()
                self.turn_overflow = False
                self.fragments = []
        # The independent safety decoder always receives unfiltered samples
        # from the matching pre-roll, even when recognition uses suppression.
        for index, audio in enumerate(update.frames, -len(update.frames)):
            if self.safety_triggered:
                break
            if self.turn_audio is not None:
                if len(self.turn_audio) + len(audio) <= 20 * SAMPLE_RATE * 2:
                    self.turn_audio.extend(audio)
                else:
                    self.turn_overflow = True
            if self.stop_decoder is not None:
                raw = self.stop_frames[index] if self.stop_frames is not None else audio
                self.stop_decoder.AcceptWaveform(raw)
                if self.raw_safety is not None and self.noise.floor:
                    self.raw_safety.AcceptWaveform(raw)
            if self.recognizer.AcceptWaveform(audio):
                self._finish_segment()
                continue
            partial = json.loads(self.recognizer.PartialResult()).get("partial", "").strip()
            if (self.raw_safety is not None and self.noise.floor and not getattr(self, "fragments", ())
                    and not update.voiced and not update.ended):
                # Under sustained noise, require agreement between open
                # vocabulary and the safety grammar on the raw input.
                raw_partial = json.loads(self.raw_safety.PartialResult()).get("partial", "").strip()
                if parse_spoken_command(raw_partial).action in {"stop", "emergency_on"}:
                    candidate = json.loads(self.stop_decoder.PartialResult()).get("partial", "").strip()
                    if candidate == raw_partial and not STOP_VETO.intersection(partial.split()):
                        self.safety_triggered = True
                        self.deliver(raw_partial)
                        break
            if (self.time_responses and self.read_only_query and self.turn_audio is not None
                    and not self.fragments and not update.voiced and not update.ended):
                # Never shorten the consent, movement or wake-word gates.
                # This is an endpoint hint only. The actual transcript still
                # needs a complete recogniser result and its confidence gate.
                query = partial.replace(" or in ", " in ")
                self.voice_gate.read_only_end = bool(
                    query.endswith((" room", " classroom", " are there")) and self.read_only_query(query)
                )
            if partial and self.on_address and not self.address_sent and not self._recovering:
                # A mention in the middle of a sentence is not an address.
                # On mixed playback Vosk sometimes reduces "hey" to "a".
                words = partial.split()
                name = next((w for w in words[:2] if w in ("robot", "tulpar", "tolpar")), None)
                mixed = words[:2] == ["a", "robot"] and len(words) > 2 and words[2] in {
                    "how", "why", "where", "what", "when", "can", "could", "please"}
                if name and (mixed or strip_conversation_wake_word(partial) is not None):
                    self.address_sent = True
                    self.on_address(AddressCue(captured_at, name))
            if partial and parse_spoken_command(partial).action in {"stop", "emergency_on"}:
                # A second fragment of this utterance must not restart motion.
                self.safety_triggered = True
                self.deliver(partial)
        if update.ended:
            if not self.safety_triggered:
                self._finish_segment()
            if self.safety_triggered:
                # Reset alone can carry the tail of an interrupted "stop" into
                # the next turn. Flush it without dispatching another command.
                self.recognizer.FinalResult()
                if self.stop_decoder is not None:
                    self.stop_decoder.Reset()
                if self.raw_safety is not None:
                    self.raw_safety.Reset()
            self.recognizer.Reset()
            if self.second_pass:
                self._finish_turn(read_only_end=update.early)
        if self._recovering and not self.voice_gate.active and self._quiet_frames >= self.voice_gate.release_silence_frames:
            self._recovering = False

    def _consume_stream(self, stream):
        last_block = monotonic()
        while not self._stop.is_set():
            try:
                block, captured_at, epoch = self._audio.get(timeout=0.2)
            except Empty:
                if not getattr(stream, "active", True) or monotonic() - last_block > 2.:
                    raise OSError("Input stream is no longer delivering frames")
                continue
            last_block = monotonic()
            if epoch != self._capture_epoch:
                continue
            gap = epoch != self._decode_epoch
            if gap:
                self._recover_capture(epoch)
            for offset in range(0, len(block) - FRAME_BYTES + 1, FRAME_BYTES):
                queued_audio_s = (len(block) - offset - FRAME_BYTES) / (2 * SAMPLE_RATE)
                self.feed_frame(block[offset:offset + FRAME_BYTES], captured_at - queued_audio_s)
            self.meter.observe(block, captured_at, voiced=self.voice_gate.last_frame_voiced, gap=gap)

    def _connect(self, sd):
        # Retry device errors only. Reloading recognition models for every device
        # fault can leave multiple large native decoders competing for memory.
        retry = (.5, 1.5, 4.) if self._background else ()
        failures = 0
        while not self._stop.is_set():
            began = monotonic()
            try:
                with sd.RawInputStream(
                    samplerate=SAMPLE_RATE, blocksize=FRAME_BYTES // 2, dtype="int16",
                    channels=1, callback=self._audio_callback,
                ) as stream:
                    if self._stop.is_set():
                        return
                    if self.second_pass and not self._ready.is_set():
                        self.second_pass.start()
                    self.live_since = began
                    self.connection = "ready"
                    self._ready.set()
                    self._consume_stream(stream)
                    return
            except (OSError, getattr(sd, "PortAudioError", OSError)):
                if self._stop.is_set():
                    return
                if monotonic() - began >= 30. and self.live_since == began:
                    failures = 0
                if failures >= len(retry):
                    raise
                self.connection = "retry"
                self.live_since = None
                self._capture_epoch += 1
                self._recover_capture(self._capture_epoch)
                self.meter = InputMeter()
                if self._stop.wait(retry[failures]):
                    return
                failures += 1

    def _listen(self):
        try:
            import sounddevice as sd
            from vosk import Model, SetLogLevel

            SetLogLevel(-1)
            self.prepare_decoder(Model(str(self.model_path)))
            self._connect(sd)
        except Exception as error:
            if not self._stop.is_set():
                self.connection = "failed"
                self.live_since = None
                if self.second_pass:
                    self.second_pass.invalidate(close=True)
                if not self._ready.is_set():
                    self._startup_error = f"Microphone input could not start: {error}"
                    self._ready.set()
                    if self._background:
                        self.on_error("Microphone input could not start.")
                else:
                    self.on_error(f"Microphone input stopped: {error}")
        finally:
            self._discard_buffers()
            if self._stop.is_set():
                self.connection = "off"
