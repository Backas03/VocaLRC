import json
import os
import tempfile
import time
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
CORPUS = ROOT / "data" / "corpus"
MANIFEST = CORPUS / "manifest.jsonl"
OPTOUT = CORPUS / "optout.txt"
RAW = CORPUS / "raw"
ASR = CORPUS / "asr"
LOCK_STALE = 60
LOCK_POLL = 0.05
AUDIO = CORPUS / "audio"
LYRICS = CORPUS / "lyrics"
SHARDS = CORPUS / "shards"
REPORTS = ROOT / "results" / "reports"

CATALOGED = "cataloged"
AUDIO_FETCHED = "audio_fetched"
LYRICS_FETCHED = "lyrics_fetched"
LABELED = "labeled"
SHARD_WRITTEN = "shard_written"
REJECTED = "rejected"
OPTED_OUT = "opted_out"

TRANSITIONS = {
    CATALOGED: {AUDIO_FETCHED, REJECTED, OPTED_OUT},
    AUDIO_FETCHED: {LYRICS_FETCHED, REJECTED, OPTED_OUT},
    LYRICS_FETCHED: {LABELED, REJECTED, OPTED_OUT},
    LABELED: {SHARD_WRITTEN, LABELED, REJECTED, OPTED_OUT},
    SHARD_WRITTEN: {LABELED, REJECTED, OPTED_OUT},
    REJECTED: {OPTED_OUT},
    OPTED_OUT: set(),
}
STATES = tuple(TRANSITIONS)
LICENSES = ("allowed", "forbidden", "unknown")

DEFAULTS = {
    "title": "",
    "artist": "",
    "producers": [],
    "vocal": "",
    "language": "ja",
    "duration": None,
    "vocadb": None,
    "youtube": None,
    "nico": None,
    "urls": [],
    "source": "vocadb",
    "license": "unknown",
    "opt_out": False,
    "state": CATALOGED,
    "reason": None,
    "vocadb_lyrics": None,
    "lrclib": None,
    "lrclib_gap": None,
    "offset": None,
    "filter": None,
    "split": None,
}


class TransitionError(ValueError):
    pass


class LockTimeout(TimeoutError):
    pass


def now():
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def new_record(song_id, **fields):
    unknown = set(fields) - set(DEFAULTS)
    if unknown:
        raise KeyError(", ".join(sorted(unknown)))
    stamp = now()
    record = {"id": song_id, **json.loads(json.dumps(DEFAULTS)), **fields, "created_at": stamp, "updated_at": stamp}
    if record["state"] not in TRANSITIONS:
        raise TransitionError(record["state"])
    return record


def load(path=MANIFEST):
    path = Path(path)
    if not path.is_file():
        return {}
    records = {}
    rows = path.read_text(encoding="utf-8").split("\n")
    last = max((i for i, row in enumerate(rows) if row.strip()), default=-1)
    for i, row in enumerate(rows):
        if not row.strip():
            continue
        try:
            record = json.loads(row)
        except json.JSONDecodeError:
            if i == last:
                break
            raise
        records[record["id"]] = record
    return records


def dumps(record):
    return json.dumps(record, ensure_ascii=False, sort_keys=True)


def save(records, path=MANIFEST):
    write_atomic(path, "".join(dumps(record) + "\n" for record in records.values()))


def write_atomic(path, text):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    handle, temp = tempfile.mkstemp(dir=path.parent, prefix=path.name + ".", suffix=".tmp")
    try:
        with os.fdopen(handle, "w", encoding="utf-8", newline="\n") as stream:
            stream.write(text)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temp, path)
    except BaseException:
        Path(temp).unlink(missing_ok=True)
        raise


def append(record, path=MANIFEST):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a+b") as stream:
        stream.seek(0, os.SEEK_END)
        if stream.tell():
            stream.seek(-1, os.SEEK_END)
            if stream.read(1) != b"\n":
                stream.seek(0)
                stream.truncate(stream.read().rfind(b"\n") + 1)
        stream.write((dumps(record) + "\n").encode("utf-8"))
        stream.flush()
        os.fsync(stream.fileno())


def upsert(records, record):
    unknown = set(record) - set(DEFAULTS) - {"id", "created_at", "updated_at"}
    if unknown:
        raise KeyError(", ".join(sorted(unknown)))
    current = records.get(record["id"])
    if current is None:
        merged = new_record(record["id"], **{k: v for k, v in record.items() if k in DEFAULTS})
    else:
        if "state" in record and record["state"] != current["state"]:
            raise TransitionError("use transition() to change state")
        merged = {**current, **{k: v for k, v in record.items() if k not in ("created_at", "updated_at")}}
        merged["updated_at"] = now()
    records[merged["id"]] = merged
    return merged


@contextmanager
def locked(path=MANIFEST, timeout=120):
    path = Path(path)
    lock = path.with_name(path.name + ".lock")
    lock.parent.mkdir(parents=True, exist_ok=True)
    deadline = time.monotonic() + timeout
    while True:
        try:
            handle = os.open(lock, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
            break
        except (FileExistsError, PermissionError):
            try:
                if time.time() - lock.stat().st_mtime > LOCK_STALE:
                    lock.unlink(missing_ok=True)
                    continue
            except (FileNotFoundError, PermissionError):
                pass
            if time.monotonic() > deadline:
                raise LockTimeout(str(lock))
            time.sleep(LOCK_POLL)
    try:
        os.write(handle, str(os.getpid()).encode())
        os.close(handle)
        yield
    finally:
        lock.unlink(missing_ok=True)


def latest(song_id, path=MANIFEST):
    path = Path(path)
    if not path.is_file():
        return None
    needle = '"id": ' + json.dumps(song_id, ensure_ascii=False)
    for row in reversed(path.read_text(encoding="utf-8").split("\n")):
        if needle not in row:
            continue
        try:
            record = json.loads(row)
        except json.JSONDecodeError:
            continue
        if record.get("id") == song_id:
            return record
    return None


def put(record, path=MANIFEST):
    with locked(path):
        current = latest(record["id"], path)
        merged = upsert({} if current is None else {current["id"]: current}, record)
        append(merged, path)
    return merged


def commit(song_id, state=None, reason=None, path=MANIFEST, **fields):
    unknown = set(fields) - set(DEFAULTS) | {"state"} & set(fields)
    if unknown:
        raise KeyError(", ".join(sorted(unknown)))
    with locked(path):
        record = latest(song_id, path)
        if record is None:
            raise KeyError(song_id)
        record.update(fields)
        if state is None:
            record["updated_at"] = now()
        else:
            transition(record, state, reason)
        append(record, path)
    return record


def compact(path=MANIFEST):
    with locked(path):
        records = load(path)
        save(records, path)
    return records


def can_transition(source, target):
    return target in TRANSITIONS.get(source, set())


def transition(record, target, reason=None):
    if not can_transition(record["state"], target):
        raise TransitionError(f"{record['id']}: {record['state']} -> {target}")
    record["state"] = target
    record["reason"] = reason
    if target == OPTED_OUT:
        record["opt_out"] = True
    record["updated_at"] = now()
    return record


def load_optout(path=OPTOUT):
    path = Path(path)
    if not path.is_file():
        return set()
    entries = set()
    for raw in path.read_text(encoding="utf-8-sig").splitlines():
        row = raw.split("#", 1)[0].strip()
        if not row:
            continue
        kind, sep, value = row.partition(":")
        if not sep or kind.strip() not in ("id", "vocadb", "artist"):
            raise ValueError(f"bad opt-out entry: {raw}")
        entries.add((kind.strip(), value.strip()))
    return entries


def is_opted_out(record, entries):
    keys = {("id", str(record["id"])), ("artist", record.get("artist") or "")}
    if record.get("vocadb") is not None:
        keys.add(("vocadb", str(record["vocadb"])))
    keys.update(("artist", str(name)) for name in record.get("producers") or [])
    return record.get("opt_out") or bool(keys & entries)


def apply_optout(records, entries):
    changed = []
    for record in records.values():
        if record["state"] != OPTED_OUT and is_opted_out(record, entries):
            transition(record, OPTED_OUT, "opt-out list")
            changed.append(record["id"])
    return changed


def is_trainable(record, licenses=("allowed",)):
    return record["state"] == SHARD_WRITTEN and record["license"] in licenses and not record["opt_out"]


def in_state(records, *states):
    return [record for record in records.values() if record["state"] in states]


def counts(records):
    tally = {state: 0 for state in STATES}
    for record in records.values():
        tally[record["state"]] += 1
    return tally


def audio_path(record):
    return AUDIO / (record["id"] + ".flac")


def raw_path(record, extension):
    return RAW / f"{record['id']}.{extension.lstrip('.')}"


def asr_path(record):
    return ASR / (record["id"] + ".json")


def lyrics_path(record, source):
    return LYRICS / f"{record['id']}.{source}.{'lrc' if source == 'lrclib' else 'txt'}"


def write_report(stage, payload):
    path = REPORTS / (stage + ".json")
    write_atomic(path, json.dumps({"stage": stage, "written_at": now(), **payload}, ensure_ascii=False, indent=2) + "\n")
    return path
