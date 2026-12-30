"""Compare the frozen audio pilots on synthetic input. No mic, network or actuators.

Run from the repository root with python -B -m research.audio_eval.probe_exports.
The Vosk reference uses the same speech gate and Stop assistant as the offline
speech comparison. This measures isolated words, not full dialogue or emotion.
"""
from __future__ import annotations

from collections import Counter
import hashlib
import io
import json
import math
import os
from pathlib import Path
import platform
import statistics
import subprocess
import sys
import time

from core.audio_features import RATE, mfcc_summary, pcm16_mono_to_wav
from core.experiment import fingerprint, frames, synthesise
from core.speech_robustness import noisy


ROOT = Path(__file__).resolve().parents[2]
MODELS = Path(__file__).resolve().parent / "models"
# These are locally produced sklearn pipelines. A checksum supplied with an
# arbitrary pickle is not a trust boundary. Allow only the archived exports.
FROZEN = {
    "speech_commands": ("speech_commands_v0.02.joblib",
                        "9ef9f9cd79163abdfeb47db271a3c996a963b03c9d524883be7f380ddb20802b"),
    "ravdess": ("ravdess_emotion.joblib",
                "033535a729b4f723c9b2beecc83a3ef9d5f77f00fd95bc137456771f38356bae"),
}
KEYWORDS = ("down", "go", "left", "no", "off", "on", "right", "stop", "up", "yes")
NEGATIVES = ("chair", "wave", "nod", "screen", "orbit", "quiet", "hold on", "do not move")
SENTENCES = (
    "The book is next to the chair.", "We can see the moon.",
    "The lecture will start soon.", "Here is a pencil.",
    "Could you explain the diagram?", "The door is behind us.",
    "I can see a blue circle.", "We are going back to the desk.",
)
CONDITIONS = (("normal", 0, None), ("noisy", 0, 12), ("faster", 2, None))


def checked_bytes(folder, manifest, key):
    filename, expected = FROZEN[key]
    path = folder / filename
    if path.is_symlink() or path.resolve().parent != folder.resolve():
        raise ValueError("Unsafe model path")
    data = path.read_bytes()
    if (hashlib.sha256(data).hexdigest() != expected or
            manifest["artifacts_sha256"][filename] != expected):
        raise ValueError(f"Unrecognised model export: {filename}")
    return data


def load_exports():
    meta = json.loads((MODELS / "manifest.json").read_text(encoding="utf8"))
    data = {key: checked_bytes(MODELS, meta, key) for key in FROZEN}
    # Match the training environment without modifying installed packages.
    deps = MODELS.parent / "_deps"
    if deps.is_dir() and str(deps) not in sys.path:
        sys.path.append(str(deps))
    import joblib
    import numpy as np
    import scipy
    import soundfile
    import sklearn
    models = {k: joblib.load(io.BytesIO(v)) for k, v in data.items()}
    expected = {"speech_commands": (*KEYWORDS, "_silence_", "_unknown_"),
                "ravdess": ("neutral", "calm", "happy", "sad", "angry", "fearful", "disgust", "surprised")}
    for k, clf in models.items():
        if (tuple(meta["labels"][k]) != expected[k] or clf.n_features_in_ != 26
                or clf.classes_.tolist() != list(range(len(expected[k])))):
            raise ValueError("Incompatible feature or class order")
    versions = dict(python=platform.python_version(), numpy=np.__version__, sklearn=sklearn.__version__,
                    soundfile=soundfile.__version__, scipy=scipy.__version__, joblib=joblib.__version__)
    return meta, models, versions


def predict(model, labels, pcm, seconds):
    # Identical preprocessing to run_baselines, including the training window.
    wav = pcm16_mono_to_wav(pcm)
    vector = mfcc_summary(wav, target_seconds=seconds)
    if len(vector) != 26 or not all(map(math.isfinite, vector)):
        raise ValueError("Invalid MFCC vector")
    return labels[int(model.predict(vector.reshape(1, -1))[0])]


def timed(call, *args):
    start = time.perf_counter_ns()
    result = call(*args)
    return result, round((time.perf_counter_ns() - start) / 1e6, 3)


def prepare_reference(model, path):
    from core.microphone import VoskMicrophone

    def error(message):
        raise RuntimeError(message)

    turns = []
    decoder = VoskMicrophone(path, turns.append, error, stop_assist=True)
    decoder.prepare_decoder(model)
    return decoder, turns


def reference(decoder, turns, pcm):
    # The same PCM and endpoint silence as the isolated offline comparison.
    for block in frames(pcm):
        decoder.feed_frame(block)
    if not turns:
        return "no_turn"
    if len(turns) != 1:
        return "multiple_turns"
    word = turns[0].strip().casefold()
    return word if word in KEYWORDS else "_unknown_"


def score(rows, field):
    if not rows:
        raise ValueError("No trials")
    positive = [r for r in rows if r["expected"] in KEYWORDS]
    negative = [r for r in rows if r["expected"] not in KEYWORDS]
    stop = [r for r in rows if r["expected"] == "stop"]
    times = sorted(r[field + "_ms"] for r in rows)
    if any(not math.isfinite(t) or t < 0 for t in times):
        raise ValueError("Invalid compute time")
    return dict(
        keywords=len(positive), correct=sum(r["expected"] == r[field] for r in positive),
        substitutions=sum(r[field] in KEYWORDS and r[field] != r["expected"] for r in positive),
        negatives=len(negative), false_accepts=sum(r[field] in KEYWORDS for r in negative),
        silence_false_accepts=sum(r[field] in KEYWORDS and r["expected"] == "_silence_" for r in negative),
        stops=len(stop), missed_stops=sum(r[field] != "stop" for r in stop),
        false_stops=sum(r[field] == "stop" and r["expected"] != "stop" for r in rows),
        no_turn=sum(r[field] == "no_turn" for r in positive),
        multiple_turns=sum(r[field] == "multiple_turns" for r in rows),
        median_compute_ms=round(statistics.median(times), 3),
        p95_compute_ms=times[math.ceil(.95 * len(times)) - 1],
    )


def stability(rows):
    if not rows:
        raise ValueError("No vocal probes")
    predictions = {}
    for row in rows:
        variants = predictions.setdefault(row["sentence"], {})
        if row["condition"] in variants:
            raise ValueError("Duplicate speech variant")
        variants[row["condition"]] = row["label"]
    if any(set(d) != {x[0] for x in CONDITIONS} for d in predictions.values()):
        raise ValueError("Unpaired speech variants")
    return dict(
        sentences=len(predictions), utterances=len(rows),
        label_histogram=dict(Counter(r["label"] for r in rows)),
        changed_in_noise=sum(v["normal"] != v["noisy"] for v in predictions.values()),
        changed_at_higher_rate=sum(v["normal"] != v["faster"] for v in predictions.values()),
        median_compute_ms=round(statistics.median(r["compute_ms"] for r in rows), 3),
        emotional_ground_truth=False,
    )


def provenance():
    here = Path(__file__).resolve().relative_to(ROOT).as_posix()

    def git(*args):
        return subprocess.check_output(["git", *args], cwd=ROOT, text=True).strip()

    return dict(
        revision=git("rev-parse", "HEAD"),
        probe_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        probe_in_head=(git("ls-files", "--", here) == here and
                       not git("status", "--porcelain", "--", here, "core")),
    )


def run():
    source = provenance()
    meta, models, versions = load_exports()
    from vosk import Model, SetLogLevel
    from threadpoolctl import threadpool_limits
    from core.microphone import resolve_vosk_model_path
    from importlib.metadata import version
    path = resolve_vosk_model_path(os.getenv("TULPAR_VOSK_MODEL"), ROOT)
    if not path or not path.is_dir():
        raise RuntimeError("Install the local English Vosk model first")
    versions["vosk"] = version("vosk")
    SetLogLevel(-1)
    vosk_model = Model(str(path))
    inputs = (*KEYWORDS, *NEGATIVES, *SENTENCES)
    generated = {rate: synthesise(inputs, rate=rate) for rate in sorted({r for _, r, _ in CONDITIONS})}
    voices = {voice for voice, _ in generated.values()}
    if len(voices) != 1:
        raise RuntimeError("SAPI voice changed during the run")
    words, tones = [], []
    with threadpool_limits(limits=1):
        # Load lazy numeric kernels before measuring single-clip cost.
        for key, duration in (("speech_commands", 1.), ("ravdess", 4.)):
            predict(models[key], meta["labels"][key], bytes(2 * RATE), duration)
        for name, rate, snr in CONDITIONS:
            clips = generated[rate][1]
            for i, prompt in enumerate((*KEYWORDS, *NEGATIVES, None)):
                # Keep an identical silent control under each condition.
                pcm = noisy(clips[prompt], snr, 1300+i) if prompt else bytes(2 * RATE)
                expected = prompt if prompt in KEYWORDS else "_unknown_" if prompt else "_silence_"
                label, elapsed = timed(predict, models["speech_commands"], meta["labels"]["speech_commands"], pcm, 1.)
                (decoder, turns), setup = timed(prepare_reference, vosk_model, path)
                other, other_elapsed = timed(reference, decoder, turns, pcm)
                words.append(dict(condition=name, stimulus=prompt or "silence", expected=expected,
                                  pilot=label, pilot_ms=elapsed, vosk=other, vosk_ms=other_elapsed,
                                  decoder_setup_ms=setup, audio_samples=len(pcm)//2))
            for i, sentence in enumerate(SENTENCES):
                pcm = noisy(clips[sentence], snr, 1700+i)
                label, elapsed = timed(predict, models["ravdess"], meta["labels"]["ravdess"], pcm, 4.)
                tones.append(dict(condition=name, sentence=i, label=label, compute_ms=elapsed,
                                  audio_samples=len(pcm)//2))
            print(name, len(words), "word/negative trials,", len(tones), "synthetic vocal probes", flush=True)
    if provenance() != source:
        raise RuntimeError("Build changed during measurement")
    return dict(
        **source,
        versions=versions, voice=voices.pop(), sample_rate=RATE, model=Path(path).name,
        microphone=False, pcm_saved=False, motor_control=False, model_files=meta["artifacts_sha256"],
        conditions=CONDITIONS, stimulus_sha256=fingerprint([inputs, CONDITIONS]),
        clipped=dict(keywords=sum(row["audio_samples"] > RATE for row in words),
                     vocal=sum(row["audio_samples"] > 4*RATE for row in tones)),
        held_out_test=meta["held_out_test_metrics"],
        keyword_summary={method:score(words, method) for method in ("pilot", "vosk")},
        by_condition={name:{method:score([r for r in words if r["condition"] == name], method)
                            for method in ("pilot", "vosk")} for name, _, _ in CONDITIONS},
        tone_summary=stability(tones), word_trials=words, vocal_probes=tones,
        notes=[
            "One synthetic voice. Keyword counts are exact isolated-word matches, not intent accuracy.",
            "Vosk uses the offline speech gate and Stop assistant without Whisper. No actions are issued.",
            "Compute time excludes model load, decoder setup and synthesis. No real-time pacing.",
            "The Vosk reference uses a new decoder per clip and includes endpoint silence.",
            "The 1 s pilot truncates longer inputs. Three silent controls repeat the same zero waveform.",
            "The 4 s acted-voice labels are unverified. Rate and noise changes are not emotional ground truth.",
        ],
    )


if __name__ == "__main__":
    destination = ROOT / "outputs" / "voice" / "pilot-comparison.json"
    report = run()
    destination.parent.mkdir(exist_ok=True, parents=True)
    tmp = destination.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(report, indent=2, allow_nan=False), encoding="utf8")
    tmp.replace(destination)
    print(json.dumps({key: report[key] for key in ("keyword_summary", "tone_summary")}, indent=2))
    print(destination)
