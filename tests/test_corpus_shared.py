import os
import threading
import time

import pytest

from vocalrc import corpus


def seed(path, count):
    for index in range(count):
        corpus.put({"id": f"v{index}", "title": f"song {index}"}, path)


def test_put_creates_then_merges_without_changing_state(tmp_path):
    path = tmp_path / "manifest.jsonl"
    corpus.put({"id": "v1", "title": "a"}, path)
    corpus.commit("v1", corpus.AUDIO_FETCHED, path=path)
    merged = corpus.put({"id": "v1", "title": "b", "youtube": "abc"}, path)
    assert merged["state"] == corpus.AUDIO_FETCHED
    assert corpus.load(path)["v1"]["title"] == "b"
    assert corpus.load(path)["v1"]["youtube"] == "abc"


def test_commit_rereads_the_latest_record(tmp_path):
    path = tmp_path / "manifest.jsonl"
    seed(path, 2)
    corpus.commit("v0", duration=200, path=path)
    record = corpus.commit("v0", corpus.AUDIO_FETCHED, path=path)
    assert record["duration"] == 200
    assert record["state"] == corpus.AUDIO_FETCHED
    assert corpus.load(path)["v1"]["state"] == corpus.CATALOGED


def test_commit_rejects_unknown_ids_fields_and_bad_transitions(tmp_path):
    path = tmp_path / "manifest.jsonl"
    seed(path, 1)
    with pytest.raises(KeyError):
        corpus.commit("v9", path=path)
    with pytest.raises(KeyError):
        corpus.commit("v0", path=path, nope=1)
    with pytest.raises(corpus.TransitionError):
        corpus.commit("v0", corpus.LABELED, path=path)
    assert corpus.load(path)["v0"]["state"] == corpus.CATALOGED


def test_latest_does_not_confuse_ids_that_share_a_prefix(tmp_path):
    path = tmp_path / "manifest.jsonl"
    corpus.put({"id": "v12", "title": '"id": "v1"'}, path)
    assert corpus.latest("v1", path) is None
    assert corpus.latest("v12", path)["id"] == "v12"


def test_compact_keeps_catalog_order_and_drops_old_lines(tmp_path):
    path = tmp_path / "manifest.jsonl"
    seed(path, 3)
    corpus.commit("v0", corpus.AUDIO_FETCHED, path=path)
    records = corpus.compact(path)
    assert list(records) == ["v0", "v1", "v2"]
    assert len(path.read_text(encoding="utf-8").splitlines()) == 3
    assert corpus.load(path)["v0"]["state"] == corpus.AUDIO_FETCHED


def test_commits_from_several_writers_all_land(tmp_path):
    path = tmp_path / "manifest.jsonl"
    seed(path, 40)

    def work(ids):
        for song_id in ids:
            corpus.commit(song_id, corpus.AUDIO_FETCHED, path=path)

    threads = [threading.Thread(target=work, args=([f"v{i}" for i in range(start, 40, 4)],)) for start in range(4)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    assert corpus.counts(corpus.load(path))[corpus.AUDIO_FETCHED] == 40


def test_lock_waits_then_times_out_and_steals_a_stale_lock(tmp_path):
    path = tmp_path / "manifest.jsonl"
    lock = tmp_path / "manifest.jsonl.lock"
    lock.write_text("1")
    with pytest.raises(corpus.LockTimeout):
        with corpus.locked(path, timeout=0.2):
            pass
    old = time.time() - corpus.LOCK_STALE - 5
    os.utime(lock, (old, old))
    with corpus.locked(path, timeout=0.2):
        assert lock.is_file()
    assert not lock.exists()


def test_trainable_accepts_a_wider_license_set_only_when_asked():
    record = corpus.new_record("v1", state=corpus.SHARD_WRITTEN)
    assert not corpus.is_trainable(record)
    assert corpus.is_trainable(record, licenses=("allowed", "unknown"))
    record["opt_out"] = True
    assert not corpus.is_trainable(record, licenses=("allowed", "unknown"))


def test_raw_and_asr_paths_are_keyed_by_id():
    record = corpus.new_record("v7")
    assert corpus.raw_path(record, ".webm").name == "v7.webm"
    assert corpus.asr_path(record).name == "v7.json"
