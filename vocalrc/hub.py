import hashlib
import os
import shutil
import ssl
import sys
import tempfile
import time
import urllib.request
import zipfile
from pathlib import Path

import certifi

RELEASE = "https://github.com/Backas03/VocaLRC/releases/download/model-v1"
ALIGNER = "vocalrc-align-v1"
TRANSCRIBER = "vocalrc-transcribe-v1"
FILES = {
    ALIGNER: ("joint.json", "calibration.json", "weights.pt", "voice.pt"),
    TRANSCRIBER: ("config.json", "model.bin", "preprocessor_config.json", "tokenizer.json", "vocabulary.json", "LICENSE", "NOTICE"),
}
SHA256 = {
    ALIGNER: "8d2f4c69a37d3fc58b95f9ae82ea3f0717f11bf11e28393c347d6148fe5d463f",
    TRANSCRIBER: "700d782698d9b21480d3c0e8e9ccf40cb8379f683a4803c2ce9b42d8397830d3",
}
CHUNK = 1 << 20


def cache_root():
    return Path(os.environ.get("VOCALRC_HOME") or Path.home() / ".cache" / "vocalrc")


def digest(path):
    with open(path, "rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def download(url, path):
    context = ssl.create_default_context()
    context.load_verify_locations(certifi.where())
    print(f"downloading {url}", file=sys.stderr)
    with urllib.request.urlopen(url, timeout=60, context=context) as response, open(path, "wb") as out:
        size = int(response.headers.get("Content-Length") or 0)
        while chunk := response.read(CHUNK):
            out.write(chunk)
            if size and sys.stderr.isatty():
                print(f"\r{100 * out.tell() // size} % of {size / 1e6:,.0f} MB", end="", file=sys.stderr, flush=True)
        if size and sys.stderr.isatty():
            print(file=sys.stderr)
        if size and out.tell() != size:
            raise ValueError("the download stopped early; run the command again")


def is_complete(folder, name):
    return all((folder / file).is_file() for file in FILES[name])


def place(unpacked, folder, name):
    for wait in (0, 0, 1, 2, 4):
        time.sleep(wait)
        try:
            unpacked.rename(folder)
            return
        except OSError as error:
            if is_complete(folder, name):
                return
            problem = error
            shutil.rmtree(folder, ignore_errors=True)
    raise ValueError(f"{folder} could not be written; close the programs that use it and run the command again") from problem


def model_path(name=ALIGNER):
    sha256 = SHA256[name]
    folder = cache_root() / sha256[:12] / name
    if is_complete(folder, name):
        return folder
    folder.parent.mkdir(parents=True, exist_ok=True)
    url = f"{RELEASE}/{name}.zip"
    with tempfile.TemporaryDirectory(dir=folder.parent) as work:
        archive = Path(work) / "model.zip"
        unpacked = Path(work) / name
        download(url, archive)
        found = digest(archive)
        if found != sha256:
            raise ValueError(f"{url} is damaged or was changed: its SHA-256 is {found}, not {sha256}")
        with zipfile.ZipFile(archive) as bundle:
            for file in FILES[name]:
                bundle.extract(file, unpacked)
        place(unpacked, folder, name)
    return folder
