import json
from pathlib import Path

from vocalrc import lrc

ROOT = Path(__file__).resolve().parent.parent
MANIFEST = ROOT / "eval" / "songs.json"
DATA = ROOT / "data" / "eval"
MODELS = ROOT / "models"
RESULTS = ROOT / "results"


def load(path=MANIFEST):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def save(songs, path=MANIFEST):
    Path(path).write_text(json.dumps(songs, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def audio_path(song):
    return DATA / (song["id"] + ".wav")


def lrc_path(song):
    return DATA / (song["id"] + ".lrc")


def is_ready(song):
    return audio_path(song).is_file() and lrc_path(song).is_file()


def selected(songs, ids):
    return [song for song in songs if not ids or song["id"] in ids]


def lines(song):
    shift = song.get("offset") or 0.0
    parsed = lrc.parse(lrc_path(song).read_text(encoding="utf-8-sig"))
    return [lrc.Line(line.start + shift, line.text) for line in parsed] if shift else parsed


def result_path(kind, system, song):
    return RESULTS / kind / system / (song["id"] + ".json")


def read_result(kind, system, song):
    path = result_path(kind, system, song)
    return json.loads(path.read_text(encoding="utf-8")) if path.is_file() else None


def write_result(kind, system, song, payload):
    path = result_path(kind, system, song)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return path


def systems(kind):
    base = RESULTS / kind
    return sorted(path.name for path in base.iterdir() if path.is_dir()) if base.is_dir() else []
