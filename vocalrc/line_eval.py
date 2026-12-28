import hashlib
import json
import statistics
from pathlib import Path

import numpy as np

from vocalrc import songs as catalog

LANGUAGES = ("ja", "ko", "en")
EXTRA = {"ja2": "ja", "ko2": "ko", "en2": "en", "jamendo": "en"}
NAMES = LANGUAGES + tuple(EXTRA)
SETS = {"ja": catalog.MANIFEST, **{name: catalog.ROOT / "eval" / f"songs_{name}.json" for name in NAMES[1:]}}
FLAGS = catalog.ROOT / "eval" / "reference_flags.json"
PICKS = catalog.ROOT / "eval" / "reference_picks.json"
TOLERANCE = 0.3
FAR = 1.0
HOP = 0.01
HOLD = 5
QUIET = 0.25
DROP = 15.0
FLOOR = -50.0
REACH = 1.0
SAME_LINE = 0.005
DECOY = "decoy"


def spoken(name):
    return EXTRA.get(name, name)


def eval_sets(names=LANGUAGES):
    return {name: [song for song in catalog.load(SETS[name]) if song["language"] == spoken(name)] for name in names}


def sung(song):
    return [line for line in catalog.lines(song) if line.text.strip()]


def read_onsets(path):
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    if isinstance(data.get("onsets"), dict) and "fingerprint" in data:
        data = data["onsets"]
    return {song: value["onsets"] if isinstance(value, dict) else value for song, value in data.items()}


def checked(song, onsets, reference):
    if len(onsets) != len(reference):
        raise ValueError(f"{song}: {len(onsets)} onsets for {len(reference)} lines")
    return onsets


def offsets(onsets, reference):
    return {index: onset - start for index, (onset, start) in enumerate(zip(onsets, reference)) if onset is not None}


def residuals(onsets, reference):
    errors = offsets(onsets, reference)
    if not errors:
        return {}
    shift = statistics.median(errors.values())
    return {index: round(error - shift, 6) for index, error in errors.items()}


def summary(songs, lines, pooled):
    return {
        "songs": songs,
        "lines": lines,
        "placed": len(pooled),
        "median": round(statistics.median(pooled), 3) if pooled else None,
        "within03": round(100 * sum(value <= TOLERANCE for value in pooled) / lines, 1) if lines else None,
        "over1": sum(value > FAR for value in pooled),
    }


def score(onsets_by_song, references, flags=None, counts=None):
    flags = flags or {}
    missing = [song for song in references if song not in onsets_by_song]
    if missing:
        raise ValueError(f"onsets lack {len(missing)} of {len(references)} songs: {', '.join(missing)}")
    songs, lines, kept, raw, clean, signed = 0, 0, 0, [], [], []
    for song, reference in references.items():
        if counts is not None and counts.get(song) != len(reference):
            raise ValueError(f"{song}: the flags were made for {counts.get(song)} lines but the song has {len(reference)}; regenerate the flags")
        drop = set(flags.get(song, ()))
        for index in sorted(drop):
            if not 0 <= index < len(reference):
                raise ValueError(f"{song}: flagged line {index} but the song has {len(reference)} lines; the flags are stale")
        residual = residuals(checked(song, onsets_by_song[song], reference), reference)
        signed += offsets(onsets_by_song[song], reference).values()
        songs += bool(residual)
        lines += len(reference)
        kept += len(reference) - len(drop)
        raw += [abs(value) for value in residual.values()]
        clean += [abs(value) for index, value in residual.items() if index not in drop]
    lag = round(statistics.median(signed), 6) if signed else 0.0
    return {
        "absolute": summary(songs, lines, [round(abs(value), 6) for value in signed]),
        "level": summary(songs, lines, [round(abs(value - lag), 6) for value in signed]),
        "lag": round(lag, 3),
        "raw": summary(songs, lines, raw),
        "clean": summary(songs, kept, clean),
        "flagged": lines - kept,
    }


def disputed(reference, onsets, miss=TOLERANCE):
    residual = residuals(checked("song", onsets, reference), reference)
    return {index for index in range(len(reference)) if index not in residual or abs(residual[index]) > miss}


def text_mark(text):
    return hashlib.sha256(text.encode("utf-8")).hexdigest()[:16]


def read_picks(path=PICKS):
    path = Path(path)
    return json.loads(path.read_text(encoding="utf-8")) if path.is_file() else {}


def corrected(song, lines, picks):
    reference = [line.start for line in lines]
    dropped = []
    for index, pick in picks.get(song, {}).items():
        index = int(index)
        if index >= len(lines) or text_mark(lines[index].text) != pick["line"] or round(abs(lines[index].start - pick["start"]), 6) > SAME_LINE:
            raise ValueError(f"{song}: line {index} changed since it was reviewed")
        if pick["sources"] == [DECOY]:
            continue
        if pick["reference"] is None:
            dropped.append(index)
        else:
            reference[index] = pick["reference"]
    return reference, sorted(dropped)


def global_lag(onsets_by_song, references):
    errors = [onset - start for song, reference in references.items() for onset, start in zip(onsets_by_song[song], reference) if onset is not None]
    return round(statistics.median(errors), 6) if errors else 0.0


def flag_lines(reference, witnesses, agree, miss, lags=None, quorum=None):
    lags = lags or [0.0] * len(witnesses)
    if len(lags) != len(witnesses):
        raise ValueError(f"{len(lags)} lags for {len(witnesses)} witnesses")
    quorum = len(witnesses) if quorum is None else quorum
    if not 2 <= quorum <= len(witnesses):
        raise ValueError(f"a quorum of {quorum} does not fit {len(witnesses)} witnesses")
    placed = [residuals(onsets, reference) for onsets in witnesses]
    flagged = []
    for index in range(len(reference)):
        corrected = sorted(witness[index] - lag for witness, lag in zip(witnesses, lags) if witness[index] is not None)
        together = any(round(corrected[first + quorum - 1] - corrected[first], 6) <= agree for first in range(len(corrected) - quorum + 1))
        if together and all(abs(residual[index]) > miss for residual in placed if index in residual):
            flagged.append(index)
    return flagged


def voice_starts(samples, rate, quiet=QUIET, drop=DROP):
    hop = max(int(rate * HOP), 1)
    frames = len(samples) // hop
    if not frames:
        return []
    power = np.mean(np.asarray(samples[: frames * hop], dtype="float64").reshape(frames, hop) ** 2, axis=1)
    level = 10 * np.log10(power + 1e-12)
    active = level > max(np.percentile(level, 95) - drop, FLOOR)
    edges = np.flatnonzero(np.diff(np.concatenate(([0], active.astype(np.int8), [0]))))
    need = int(round(quiet * rate / hop))
    starts = []
    ended = -need
    for begin, end in zip(edges[::2].tolist(), edges[1::2].tolist()):
        if end - begin < HOLD:
            continue
        if begin - ended >= need:
            starts.append(round(begin * hop / rate, 3))
        ended = end
    return starts


def nearest_starts(reference, starts, reach=REACH):
    starts = sorted(starts)
    onsets = []
    for index, start in enumerate(reference):
        near = min(starts, key=lambda found: abs(found - start), default=None)
        if near is None or round(abs(near - start), 6) > reach:
            onsets.append(None)
            continue
        owner = min(range(len(reference)), key=lambda other: abs(reference[other] - near))
        onsets.append(near if owner == index else None)
    return onsets
