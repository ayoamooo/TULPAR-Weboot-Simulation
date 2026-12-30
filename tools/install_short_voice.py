"""Explicitly install the optional, pinned English short-utterance model.

The controller never downloads a model. Run this once on a connected host.
"""
import hashlib
from pathlib import Path
from tempfile import NamedTemporaryFile
from urllib.request import urlopen


REVISION = "3d3d5dee26484f91867d81cb899cfcf72b96be6c"
SOURCE = f"https://huggingface.co/Systran/faster-whisper-base.en/resolve/{REVISION}/"
FILES = {
    "config.json": (2227, "f3bc3821e9fc76a27bae538e11ae5b677dcdd352b4600429ce7951d398569aeb"),
    "tokenizer.json": (2128466, "929c5252409436dce1b38a75d1abbcb5e132d170d8e324e4e04ed915fa2d22df"),
    "vocabulary.txt": (422309, "ff77588746d3a2595d32ab5b69ffd7b95ce2441ac57533cb66fc3eb575a115cf"),
    "model.bin": (145216508, "2a166925539a16005f14ff328359f9b9adb9dc4fb631bb3b227526862e93e2ef"),
}


def verify(path, size, digest):
    if path.stat().st_size != size:
        raise ValueError(f"Unexpected file size for {path.name}")
    with path.open("rb") as stream:
        actual = hashlib.file_digest(stream, "sha256").hexdigest()
    if actual != digest:
        raise ValueError(f"Checksum mismatch for {path.name}")


def install(folder):
    folder.mkdir(exist_ok=True, parents=True)
    for name, (size, digest) in FILES.items():
        path = folder / name
        if path.exists():
            verify(path, size, digest)
            continue
        with NamedTemporaryFile(dir=folder, suffix=".partial", delete=False) as tmp:
            partial = Path(tmp.name)
            try:
                with urlopen(SOURCE + name, timeout=120) as response:
                    while block := response.read(1 << 20):
                        if tmp.tell() + len(block) > size:
                            raise ValueError(f"Unexpected download size for {name}")
                        tmp.write(block)
                tmp.close()
                verify(partial, size, digest)
                # Create the verified destination without replacing a user's file.
                path.hardlink_to(partial)
            finally:
                tmp.close()
                partial.unlink(missing_ok=True)


if __name__ == "__main__":
    destination = Path(__file__).resolve().parents[1] / "voice-models/whisper-base.en"
    install(destination)
    print("Verified", destination)
