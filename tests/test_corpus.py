import json
import os

import pytest

from vocalrc import corpus


def manifest(tmp_path):
    return tmp_path / "corpus" / "manifest.jsonl"


def test_load_missing_file_is_empty(tmp_path):
    assert corpus.load(manifest(tmp_path)) == {}


def test_round_trip_keeps_order_and_fields(tmp_path):
    path = manifest(tmp_path)
    records = {}
    for song_id in ["v3", "v1", "v2"]:
        corpus.upsert(records, {"id": song_id, "title": "曲" + song_id, "vocadb": int(song_id[1:])})
    corpus.save(records, path)
    loaded = corpus.load(path)
    assert list(loaded) == ["v3", "v1", "v2"]
    assert loaded == records
    assert loaded["v1"]["title"] == "曲v1"
    assert loaded["v1"]["state"] == corpus.CATALOGED
    assert not list(path.parent.glob("*.tmp"))


def test_failed_atomic_write_keeps_old_file(tmp_path, monkeypatch):
    path = manifest(tmp_path)
    records = {}
    corpus.upsert(records, {"id": "v1"})
    corpus.save(records, path)
    before = path.read_bytes()

    def boom(*args):
        raise OSError("disk full")

    monkeypatch.setattr(os, "replace", boom)
    corpus.upsert(records, {"id": "v2"})
    with pytest.raises(OSError):
        corpus.save(records, path)
    assert path.read_bytes() == before
    assert sorted(p.name for p in path.parent.iterdir()) == ["manifest.jsonl"]


def test_failed_first_write_leaves_no_file(tmp_path, monkeypatch):
    path = manifest(tmp_path)
    monkeypatch.setattr(os, "fsync", lambda fd: (_ for _ in ()).throw(OSError("io")))
    with pytest.raises(OSError):
        corpus.save({"v1": corpus.new_record("v1")}, path)
    assert list(path.parent.iterdir()) == []


@pytest.mark.parametrize("chain", [
    [corpus.AUDIO_FETCHED, corpus.LYRICS_FETCHED, corpus.LABELED, corpus.SHARD_WRITTEN],
    [corpus.AUDIO_FETCHED, corpus.LYRICS_FETCHED, corpus.LABELED, corpus.SHARD_WRITTEN, corpus.LABELED],
    [corpus.AUDIO_FETCHED, corpus.REJECTED, corpus.OPTED_OUT],
    [corpus.OPTED_OUT],
])
def test_legal_transitions(chain):
    record = corpus.new_record("v1")
    for state in chain:
        corpus.transition(record, state, "why" if state == corpus.REJECTED else None)
    assert record["state"] == chain[-1]


@pytest.mark.parametrize("chain", [
    [corpus.LABELED],
    [corpus.SHARD_WRITTEN],
    [corpus.AUDIO_FETCHED, corpus.CATALOGED],
    [corpus.REJECTED, corpus.AUDIO_FETCHED],
    [corpus.OPTED_OUT, corpus.REJECTED],
    ["bogus"],
])
def test_illegal_transitions_raise(chain):
    record = corpus.new_record("v1")
    with pytest.raises(corpus.TransitionError):
        for state in chain:
            corpus.transition(record, state)


def test_rejected_keeps_reason():
    record = corpus.transition(corpus.new_record("v1"), corpus.REJECTED, "no lyrics")
    assert record["reason"] == "no lyrics"


def test_upsert_merges_and_refuses_state_change():
    records = {}
    corpus.upsert(records, {"id": "v1", "title": "a", "lrclib": 5})
    created = records["v1"]["created_at"]
    corpus.upsert(records, {"id": "v1", "offset": -1.5})
    assert records["v1"]["title"] == "a"
    assert records["v1"]["lrclib"] == 5
    assert records["v1"]["offset"] == -1.5
    assert records["v1"]["created_at"] == created
    with pytest.raises(corpus.TransitionError):
        corpus.upsert(records, {"id": "v1", "state": corpus.LABELED})
    with pytest.raises(KeyError):
        corpus.upsert(records, {"id": "v2", "nope": 1})


def test_optout_by_id_vocadb_and_artist(tmp_path):
    path = tmp_path / "optout.txt"
    path.write_text("# removal requests\nid:v1\nvocadb: 22\nartist:P名  # mail\n\n", encoding="utf-8")
    entries = corpus.load_optout(path)
    records = {}
    corpus.upsert(records, {"id": "v1"})
    corpus.upsert(records, {"id": "v2", "vocadb": 22})
    corpus.upsert(records, {"id": "v3", "producers": ["P名"]})
    corpus.upsert(records, {"id": "v4", "artist": "other"})
    corpus.transition(records["v3"], corpus.AUDIO_FETCHED)
    assert corpus.apply_optout(records, entries) == ["v1", "v2", "v3"]
    assert [r["id"] for r in corpus.in_state(records, corpus.OPTED_OUT)] == ["v1", "v2", "v3"]
    assert all(records[i]["opt_out"] for i in ["v1", "v2", "v3"])
    assert records["v4"]["state"] == corpus.CATALOGED
    assert corpus.apply_optout(records, entries) == []
    assert corpus.load_optout(tmp_path / "missing.txt") == set()


def test_bad_optout_entry_raises(tmp_path):
    path = tmp_path / "optout.txt"
    path.write_text("someone\n", encoding="utf-8")
    with pytest.raises(ValueError):
        corpus.load_optout(path)


def test_truncated_last_line_is_dropped(tmp_path):
    path = manifest(tmp_path)
    records = {}
    corpus.upsert(records, {"id": "v1"})
    corpus.upsert(records, {"id": "v2"})
    corpus.save(records, path)
    with open(path, "a", encoding="utf-8") as stream:
        stream.write('{"id": "v3", "tit')
    assert list(corpus.load(path)) == ["v1", "v2"]
    corpus.append(corpus.new_record("v3"), path)
    assert list(corpus.load(path)) == ["v1", "v2", "v3"]


def test_corrupt_middle_line_raises(tmp_path):
    path = manifest(tmp_path)
    path.parent.mkdir(parents=True)
    path.write_text('{"id": "v1"}\n{broken\n{"id": "v2"}\n', encoding="utf-8")
    with pytest.raises(json.JSONDecodeError):
        corpus.load(path)


def test_append_last_write_wins(tmp_path):
    path = manifest(tmp_path)
    record = corpus.new_record("v1")
    corpus.append(record, path)
    corpus.append(corpus.new_record("v2"), path)
    corpus.append(corpus.transition(record, corpus.AUDIO_FETCHED), path)
    loaded = corpus.load(path)
    assert list(loaded) == ["v1", "v2"]
    assert loaded["v1"]["state"] == corpus.AUDIO_FETCHED


def test_trainable_and_counts():
    records = {}
    corpus.upsert(records, {"id": "v1", "license": "allowed"})
    corpus.upsert(records, {"id": "v2", "license": "unknown"})
    for record in records.values():
        for state in [corpus.AUDIO_FETCHED, corpus.LYRICS_FETCHED, corpus.LABELED, corpus.SHARD_WRITTEN]:
            corpus.transition(record, state)
    assert [corpus.is_trainable(r) for r in records.values()] == [True, False]
    assert corpus.counts(records)[corpus.SHARD_WRITTEN] == 2
