"""Local readiness checks. Never start capture, install models or change devices."""
from __future__ import annotations

import argparse
from importlib.util import find_spec
import json
import os
from pathlib import Path
from shutil import disk_usage
import sys
from urllib.request import Request

from core.dialogue import DialogueError, urlopen
from core.microphone import resolve_vosk_model_path

ROOT = Path(__file__).resolve().parents[1]


def resource_summary(root):
    """One local snapshot. Report available resources without imposing hardware cutoffs."""
    from core.free_speech import decoder_threads
    fields = [f"{os.cpu_count() or '?'} logical CPUs", f"{decoder_threads()} threads per Whisper decoder"]
    try:
        import psutil
        available = psutil.virtual_memory().available
        fields.append(f"{available / 2**30:.1f} GiB RAM available")
    except (ImportError, OSError, AttributeError):
        pass
    try:
        fields.append(f"{disk_usage(root).free / 2**30:.1f} GiB disk free")
    except OSError:
        pass
    return " | ".join(fields)


def has_vosk(path):
    return bool(path and all((path / item).is_file() and (path / item).stat().st_size
                             for item in ("conf/model.conf", "am/final.mdl")))


def server_ready(env):
    backend = env.get("TULPAR_LLM_BACKEND", "ollama").strip().lower()
    if backend == "ollama":
        base = env.get("TULPAR_OLLAMA_URL", "http://127.0.0.1:11434")
        model = env.get("TULPAR_OLLAMA_MODEL", "qwen3:4b")
        with urlopen(Request(base.rstrip("/") + "/api/tags"), timeout=3) as reply:
            installed = json.load(reply)["models"]
        return any(m.get("name") in (model, model + ":latest") for m in installed)
    if backend in {"llama.cpp", "llamacpp", "llama-server"}:
        base = env.get("TULPAR_LLAMACPP_URL", "http://127.0.0.1:8080").rstrip("/")
        with urlopen(Request(base.removesuffix("/v1") + "/health"), timeout=3) as reply:
            return json.load(reply).get("status") == "ok"
    return False


def checks(root, env, quick):
    home = Path(env.get("WEBOTS_HOME", r"C:\Program Files\Webots"))
    yield "Python 3.11+", sys.version_info >= (3, 11), "Use the same interpreter in Webots."
    yield "Webots", any((home / "msys64/mingw64/bin" / exe).is_file()
                        for exe in ("webots.exe", "webotsw.exe")), "Set WEBOTS_HOME to the installation."
    for world in ("tulpar_aktobe", "tulpar_demo"):
        yield world, (root / "worlds" / (world + ".wbt")).is_file(), "Restore the project worlds."
    missing = [p for p in ("vosk", "webrtcvad", "sounddevice", "numpy", "cv2") if not find_spec(p)]
    yield "Python packages", not missing, "Install .[voice,vision]. Missing " + ", ".join(missing)
    model = resolve_vosk_model_path(env.get("TULPAR_VOSK_MODEL"), root)
    yield "Vosk", has_vosk(model), "Run SETUP-TULPAR-VOICE.ps1 or set TULPAR_VOSK_MODEL."
    if quick:
        return
    try:
        import sounddevice as sd
        sd.check_input_settings(samplerate=16000, channels=1, dtype="int16")
        mic = True
    except Exception:
        mic = False
    yield "Microphone format", mic, "Select a microphone that supports 16 kHz mono."
    try:
        speaker = sd.query_devices(kind="output")["max_output_channels"] > 0
    except Exception:
        speaker = False
    yield "Output device", speaker, "Select a working speaker. Check the volume separately."
    try:
        server = server_ready(env)
    except (DialogueError, OSError, KeyError, TypeError, ValueError, AttributeError):
        server = False
    yield "Local dialogue server and model", server, "Start the local server and check its model name."
    from core.free_speech import model_path
    try:
        runtime = find_spec("faster_whisper") or (root / "voice-models/whisper-runtime/faster_whisper").is_dir()
        whisper = bool(runtime and model_path(root)) and env.get("TULPAR_ASR") != "vosk"
    except OSError:
        whisper = False
    yield "Optional Whisper", whisper, "Vosk remains available if configured. See docs/aktobe.md."


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--quick", action="store_true")
    args = parser.parse_args()
    if not args.quick:
        print("[Local] " + resource_summary(ROOT))
    failed = 0
    for name, ok, tip in checks(ROOT, os.environ, args.quick):
        optional = name.startswith("Optional")
        if not ok:
            failed += not optional
            print(f"[{'optional' if optional else 'check'}] {name}. {tip}")
        elif not args.quick:
            print(f"[OK] {name}")
    if not args.quick:
        print("No audio captured. Use tools.acoustic_check for the speaker and microphone test.")
    return int(bool(failed))


if __name__ == "__main__":
    raise SystemExit(main())
