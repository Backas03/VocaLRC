import json
from pathlib import Path

import numpy as np
import soundfile
import torch
from torch.utils.data import Dataset

from vocalrc.aligner import line_target
from vocalrc.model import SAMPLE_RATE, WINDOW_SECONDS, frames_for


def read_shards(directory, split=None):
    latest = {}
    for path in sorted(Path(directory).rglob("*.jsonl")):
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
            latest[record["id"]] = record
    return [record for record in latest.values() if split is None or record.get("split") == split]


def read_segment(record):
    first = int(round(record["start"] * SAMPLE_RATE))
    count = int(round((record["end"] - record["start"]) * SAMPLE_RATE))
    with soundfile.SoundFile(record["audio"]) as stream:
        if stream.samplerate != SAMPLE_RATE:
            raise ValueError(f"{record['audio']}: {stream.samplerate} Hz")
        stream.seek(first)
        audio = stream.read(count, dtype="float32", always_2d=True)
    return audio.mean(axis=1)


def song_of(record):
    return record["id"].rpartition(":")[0]


def row_languages(records):
    from vocalrc import phones

    texts = {}
    for record in records:
        if not record.get("language"):
            texts.setdefault(song_of(record), []).append(record.get("text") or "")
    inferred = {song: phones.infer(lines) for song, lines in texts.items()}
    return {record["id"]: record.get("language") or inferred[song_of(record)] for record in records}


def target_text(record, vocab, language=None):
    if vocab.kind == "phone":
        return line_target(record["text"], vocab.kind, language or record.get("language") or "ja", vocab.lexicon)
    return record["kana"]


class SegmentDataset(Dataset):
    def __init__(self, records, vocab, extract, tokenize=None, reader=read_segment, max_seconds=WINDOW_SECONDS):
        self.vocab = vocab
        self.extract = extract
        self.tokenize = tokenize
        self.reader = reader
        self.records = []
        self.targets = []
        self.dropped = 0
        records = list(records)
        languages = row_languages(records) if vocab.kind == "phone" else {}
        for record in records:
            seconds = record["end"] - record["start"]
            target = vocab.encode(target_text(record, vocab, languages.get(record["id"]))) if 0 < seconds <= max_seconds + 1e-6 else []
            if target:
                self.records.append(record)
                self.targets.append(target)
            else:
                self.dropped += 1

    def __len__(self):
        return len(self.records)

    def __getitem__(self, index):
        record = self.records[index]
        try:
            audio = self.reader(record)
            features = torch.from_numpy(np.ascontiguousarray(self.extract(audio)))
        except Exception:
            return None
        kana = torch.tensor(self.targets[index], dtype=torch.long)
        labels = None
        if self.tokenize is not None:
            labels = torch.tensor(self.tokenize(record["text"]), dtype=torch.long)
        return {
            "id": record["id"],
            "features": features,
            "frames": frames_for(len(audio) / SAMPLE_RATE),
            "kana": kana,
            "labels": labels,
        }


def pad(sequences, value):
    width = max(len(seq) for seq in sequences)
    out = torch.full((len(sequences), width), value, dtype=torch.long)
    for row, seq in enumerate(sequences):
        out[row, : len(seq)] = seq
    return out


def collate(items):
    kept = [item for item in items if item is not None]
    failed = len(items) - len(kept)
    if not kept:
        return {"failed": failed}
    batch = {
        "failed": failed,
        "ids": [item["id"] for item in kept],
        "features": torch.stack([item["features"] for item in kept]),
        "frames": torch.tensor([item["frames"] for item in kept], dtype=torch.long),
        "kana": pad([item["kana"] for item in kept], 0),
        "kana_lengths": torch.tensor([len(item["kana"]) for item in kept], dtype=torch.long),
        "labels": None,
    }
    if all(item["labels"] is not None for item in kept):
        batch["labels"] = pad([item["labels"] for item in kept], -100)
    return batch
