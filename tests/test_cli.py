import importlib.util
import io
import os
import shutil
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import soundfile
import torch

from vocalrc import aligner, cli, hub, phones
from vocalrc import transcribe as asr

ROOT = Path(__file__).resolve().parent.parent


def load_script(name):
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture
def published(tmp_path, monkeypatch):
    site = tmp_path / "site"
    site.mkdir()
    for model, files in hub.FILES.items():
        folder = tmp_path / "models" / model
        folder.mkdir(parents=True)
        for name in files:
            (folder / name).write_bytes(name.encode())
        (folder / "train_state.pt").write_bytes(b"private")
        monkeypatch.setitem(hub.SHA256, model, load_script("pack_model").pack(folder, site / f"{model}.zip", files))
    monkeypatch.setattr(hub, "RELEASE", site.as_uri())
    monkeypatch.setenv("VOCALRC_HOME", str(tmp_path / "cache"))
    return site


@pytest.mark.parametrize("model", hub.FILES)
def test_a_model_is_downloaded_once_and_holds_only_the_released_files(published, model):
    folder = hub.model_path(model)
    assert sorted(path.name for path in folder.iterdir()) == sorted(hub.FILES[model])
    assert (folder / hub.FILES[model][0]).read_bytes() == hub.FILES[model][0].encode()
    shutil.rmtree(published)
    assert hub.model_path(model) == folder


def test_the_aligner_is_the_default_model(published):
    assert hub.model_path() == hub.model_path(hub.ALIGNER) != hub.model_path(hub.TRANSCRIBER)


def test_a_model_with_a_missing_file_is_downloaded_again(published):
    folder = hub.model_path()
    (folder / "voice.pt").unlink()
    assert hub.model_path() == folder
    assert (folder / "voice.pt").read_bytes() == b"voice.pt"


def test_a_changed_download_is_refused_and_not_kept(published, tmp_path):
    archive = published / f"{hub.ALIGNER}.zip"
    archive.write_bytes(archive.read_bytes() + b"x")
    with pytest.raises(ValueError, match="SHA-256"):
        hub.model_path()
    assert [path for path in (tmp_path / "cache").rglob("*") if path.is_file()] == []


def test_a_download_that_stops_early_is_not_called_damaged(published, tmp_path, monkeypatch):
    archive = published / f"{hub.ALIGNER}.zip"
    size = archive.stat().st_size

    class Cut(io.BytesIO):
        headers = {"Content-Length": str(size)}

    monkeypatch.setattr(hub.urllib.request, "urlopen", lambda *arguments, **options: Cut(archive.read_bytes()[:-1]))
    with pytest.raises(ValueError, match="stopped early"):
        hub.model_path()
    assert [path for path in (tmp_path / "cache").rglob("*") if path.is_file()] == []


def test_a_complete_model_placed_by_another_program_is_kept(published, tmp_path):
    folder = hub.model_path()
    unpacked = shutil.copytree(folder, tmp_path / "unpacked")
    (folder / "mark").write_bytes(b"")
    hub.place(unpacked, folder, hub.ALIGNER)
    assert (folder / "mark").is_file()


def test_a_folder_that_cannot_be_replaced_is_explained(published, monkeypatch):
    def locked(*arguments):
        raise PermissionError("in use")

    waits = []
    monkeypatch.setattr(hub.Path, "rename", locked)
    monkeypatch.setattr(hub.time, "sleep", waits.append)
    with pytest.raises(ValueError, match="close the programs"):
        hub.model_path()
    assert sum(waits) == 7


def test_a_short_lock_on_the_new_files_is_waited_out(published, monkeypatch):
    rename = Path.rename
    failures = [PermissionError("scanned"), PermissionError("scanned"), PermissionError("scanned")]

    def busy(self, target):
        if failures:
            raise failures.pop()
        return rename(self, target)

    monkeypatch.setattr(hub.Path, "rename", busy)
    monkeypatch.setattr(hub.time, "sleep", lambda seconds: None)
    assert hub.is_complete(hub.model_path(), hub.ALIGNER)


def test_a_new_release_of_a_model_does_not_reuse_the_old_files(published, monkeypatch):
    first = hub.model_path()
    monkeypatch.setitem(hub.SHA256, hub.ALIGNER, "0" * 64)
    with pytest.raises(ValueError, match="SHA-256"):
        hub.model_path()
    assert first.is_dir()


def test_packing_twice_gives_the_same_archive(tmp_path):
    files = hub.FILES[hub.ALIGNER]
    for name in files:
        (tmp_path / name).write_bytes(name.encode())
    pack = load_script("pack_model").pack
    assert pack(tmp_path, tmp_path / "a.zip", files) == pack(tmp_path, tmp_path / "b.zip", files)


class Recorder:
    def __init__(self, missing=()):
        self.missing = missing
        self.calls = []

    def align_lines(self, audio, lines, **options):
        self.calls.append((audio, lines, options))
        return [{"onset": None if index in self.missing else float(index), "end": index + 1.0, "confidence": 1.0} for index in range(len(lines))]


@pytest.fixture
def recorder(monkeypatch):
    stub = Recorder()
    stub.models = []
    monkeypatch.setattr(hub, "model_path", lambda: "model")
    monkeypatch.setattr(aligner, "load_aligner", lambda path, device, align_only: stub.models.append(path) or stub)
    return stub


@pytest.fixture
def song(tmp_path):
    path = tmp_path / "song.wav"
    soundfile.write(path, np.zeros((44100 * 2, 2), dtype="float32"), 44100)
    return str(path)


def lyrics(tmp_path, text, encoding="utf-8"):
    path = tmp_path / "lyrics.txt"
    path.write_text(text, encoding=encoding)
    return str(path)


def test_align_writes_an_lrc_file_from_a_stereo_song(recorder, song, tmp_path):
    out = tmp_path / "song.lrc"
    assert cli.main(["align", song, lyrics(tmp_path, "あさひが\n\n のぼる \n", "utf-8-sig"), "-o", str(out)]) == 0
    assert out.read_text(encoding="utf-8") == "[00:00.00]あさひが\n[00:01.00]のぼる\n"
    audio, lines, options = recorder.calls[0]
    assert audio.shape == (32000,) and audio.dtype == np.float32
    assert lines == ["あさひが", "のぼる"]
    assert options == {"language": "ja", "timing": "lrc", "words": False}


@pytest.mark.parametrize("text, options, language", [
    ("あさひがのぼる", [], "ja"),
    ("아침 해가 떠오른다", [], "ko"),
    ("the morning sun", [], "en"),
    ("la la la", ["--language", "ja"], "ja"),
])
def test_the_language_is_guessed_or_given(recorder, song, tmp_path, capsys, text, options, language):
    assert cli.main(["align", song, lyrics(tmp_path, text), *options]) == 0
    assert recorder.models == ["model"]
    assert recorder.calls[0][2]["language"] == language
    assert capsys.readouterr().out == f"[00:00.00]{text}\n"


def test_the_guessed_language_is_shown(recorder, song, tmp_path, capsys):
    path = lyrics(tmp_path, "the morning sun")
    assert cli.main(["align", song, path]) == 0
    assert "language: en" in capsys.readouterr().err
    assert cli.main(["align", song, path, "--language", "en"]) == 0
    assert capsys.readouterr().err == ""


def test_lyrics_may_be_an_lrc_file(recorder, song, tmp_path):
    text = "[ti:Song]\n[00:12.00]second <00:12.50>line\n[00:03.00][00:20.00]first line\n"
    assert cli.main(["align", song, lyrics(tmp_path, text)]) == 0
    assert recorder.calls[0][1] == ["first line", "second line", "first line"]


@pytest.mark.parametrize("text, lines", [
    ("[ti:Song]\n[00:01.00]one\ntwo\n[00:03.00]<00:03.00>three<00:04.00>\n", ["one", "two", "three"]),
    ("one\nChorus [1:05]\ntwo\n", ["one", "Chorus", "two"]),
    ("[00:30]\none\n\ntwo\n", ["one", "two"]),
])
def test_lines_without_a_time_tag_are_kept(recorder, song, tmp_path, text, lines):
    assert cli.main(["align", song, lyrics(tmp_path, text)]) == 0
    assert recorder.calls[0][1] == lines


def test_a_song_without_any_placed_line_writes_nothing(recorder, song, tmp_path, capsys):
    recorder.missing = (0, 1)
    out = tmp_path / "song.lrc"
    assert cli.main(["align", song, lyrics(tmp_path, "one\ntwo\n"), "-o", str(out)]) == 1
    assert "no line could be placed" in capsys.readouterr().err
    assert not out.exists()


def test_problems_are_found_before_a_model_is_loaded(recorder, song, tmp_path, capsys, monkeypatch):
    path = lyrics(tmp_path, "one")
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    silent = tmp_path / "silent.wav"
    soundfile.write(silent, np.zeros((0, 1), dtype="float32"), 44100)
    for arguments, message in (
        ([song, path, "--device", "cuda"], "--device cpu"),
        ([song, path, "-o", str(tmp_path / "absent" / "song.lrc")], "does not exist"),
        ([str(silent), path], "has no sound"),
    ):
        assert cli.main(["align", *arguments]) == 1
        assert message in capsys.readouterr().err
    assert recorder.models == []


def test_a_full_gpu_is_explained(recorder, song, tmp_path, capsys, monkeypatch):
    def full(*arguments, **options):
        raise torch.cuda.OutOfMemoryError("CUDA out of memory")

    monkeypatch.setattr(recorder, "align_lines", full, raising=False)
    assert cli.main(["align", song, lyrics(tmp_path, "one")]) == 1
    assert "--device cpu" in capsys.readouterr().err


@pytest.mark.parametrize("checkout", [True, False])
def test_only_a_source_checkout_moves_the_hugging_face_folder(tmp_path, checkout):
    shutil.copytree(ROOT / "vocalrc", tmp_path / "vocalrc", ignore=shutil.ignore_patterns("__pycache__"))
    if checkout:
        (tmp_path / "pyproject.toml").write_text("", encoding="utf-8")
    env = {key: value for key, value in os.environ.items() if key != "HF_HOME"}
    code = "import os, vocalrc.model; print(vocalrc.__file__); print(os.environ.get('HF_HOME'))"
    done = subprocess.run([sys.executable, "-c", code], cwd=tmp_path, env={**env, "PYTHONPATH": str(tmp_path)}, capture_output=True, text=True, check=True)
    file, home = done.stdout.split("\n")[:2]
    assert Path(file).is_relative_to(tmp_path)
    assert home == (str(tmp_path / "models") if checkout else "None")


def test_lines_without_a_place_are_reported(recorder, song, tmp_path, capsys):
    recorder.missing = (1,)
    assert cli.main(["align", song, lyrics(tmp_path, "one\ntwo\n")]) == 0
    out, err = capsys.readouterr()
    assert out == "[00:00.00]one\ntwo\n"
    assert "1 of 2 lines" in err


def test_bad_input_is_explained_without_a_traceback(recorder, song, tmp_path, capsys):
    good = lyrics(tmp_path, "one")
    noise = tmp_path / "noise.mp3"
    noise.write_bytes(b"not audio")
    legacy = tmp_path / "legacy.txt"
    legacy.write_bytes("아침".encode("cp949"))
    empty = tmp_path / "empty.txt"
    empty.write_text("\n \n", encoding="utf-8")
    for song_path, lyrics_path, message in (
        (tmp_path / "absent.mp3", good, "does not exist"),
        (noise, good, "could not be read"),
        (song, legacy, "not UTF-8"),
        (song, empty, "has no lyrics"),
        (song, tmp_path / "absent.txt", "absent.txt"),
    ):
        assert cli.main(["align", str(song_path), str(lyrics_path)]) == 1
        assert message in capsys.readouterr().err
    assert recorder.calls == []


class Listener:
    def __init__(self, lines=(" 朝日が", "", "昇る "), heard="ja"):
        self.lines = lines
        self.heard = heard
        self.calls = []

    def transcribe(self, audio, **options):
        self.calls.append((audio, options))
        return (SimpleNamespace(text=line) for line in self.lines), SimpleNamespace(language=self.heard)


@pytest.fixture
def listener(monkeypatch):
    stub = Listener()
    stub.models = []
    monkeypatch.setattr(asr, "load_transcriber", lambda device: stub.models.append(device) or stub)
    return stub


def test_transcribe_writes_one_line_per_row_that_align_can_read(listener, song, tmp_path, capsys):
    out = tmp_path / "lyrics.txt"
    assert cli.main(["transcribe", song, "-o", str(out), "--device", "cpu"]) == 0
    assert out.read_bytes().decode("utf-8").splitlines() == ["朝日が", "昇る"]
    assert cli.read_lyrics(out) == ["朝日が", "昇る"]
    assert "language: ja" in capsys.readouterr().err
    assert listener.models == ["cpu"]
    audio, options = listener.calls[0]
    assert audio.shape == (32000,) and audio.dtype == np.float32
    assert options == {"language": None, "beam_size": 5, "condition_on_previous_text": False, "language_detection_segments": 4}


def test_a_given_language_is_used_for_transcribing(listener, song, capsys):
    assert cli.main(["transcribe", song, "--language", "ko"]) == 0
    out, err = capsys.readouterr()
    assert out == "朝日が\n昇る\n" and err == ""
    assert listener.calls[0][1]["language"] == "ko"


def test_a_song_without_lyrics_writes_nothing(listener, song, tmp_path, capsys):
    listener.lines = (" ",)
    out = tmp_path / "lyrics.txt"
    assert cli.main(["transcribe", song, "-o", str(out)]) == 1
    assert "no lyrics were heard" in capsys.readouterr().err
    assert not out.exists()


@pytest.mark.parametrize("problem, device, shown", [
    ("CUDA failed with error out of memory", "cuda", "out of memory; try --device cpu"),
    ("Library libcublas.so.12 is not found or cannot be loaded", "cuda", "install nvidia-cublas-cu12 or use --device cpu"),
    ("the model is broken", "cpu", "the model is broken"),
])
def test_a_failing_device_is_explained_when_transcribing(listener, song, monkeypatch, capsys, problem, device, shown):
    def fail(*arguments, **options):
        raise RuntimeError(problem)

    monkeypatch.setattr(listener, "transcribe", fail)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    assert cli.main(["transcribe", song, "--device", device]) == 1
    assert capsys.readouterr().err.endswith(f"{shown}\n")


def test_transcribing_checks_the_song_and_the_gpu_first(listener, song, tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    assert cli.main(["transcribe", str(tmp_path / "absent.mp3")]) == 1
    assert "does not exist" in capsys.readouterr().err
    assert cli.main(["transcribe", song, "--device", "cuda"]) == 1
    assert "--device cpu" in capsys.readouterr().err
    assert listener.models == []


def test_a_missing_faster_whisper_is_explained_before_the_download(song, monkeypatch, capsys):
    monkeypatch.setattr(hub, "model_path", lambda name: pytest.fail("downloaded"))
    monkeypatch.setitem(sys.modules, "faster_whisper", None)
    assert cli.main(["transcribe", song]) == 1
    assert "vocalrc[transcribe]" in capsys.readouterr().err


@pytest.mark.parametrize("device, supported, kind", [
    ("cuda", {"int8_float16", "int8", "float16"}, "int8_float16"),
    ("cuda", {"float32"}, "auto"),
    ("cpu", {"int8", "float32"}, "int8"),
])
def test_the_transcriber_runs_in_int8_where_it_can(monkeypatch, device, supported, kind):
    made = []
    loaded = []
    monkeypatch.setitem(sys.modules, "faster_whisper", SimpleNamespace(WhisperModel=lambda path, **options: made.append((path, options))))
    monkeypatch.setitem(sys.modules, "ctranslate2", SimpleNamespace(get_supported_compute_types=lambda name: supported))
    monkeypatch.setattr(asr, "load_cublas", lambda: loaded.append(device))
    monkeypatch.setattr(hub, "model_path", lambda name: Path(name))
    asr.load_transcriber(device)
    asr.load_transcriber(device, Path("model"), "float32")
    assert made == [(hub.TRANSCRIBER, {"device": device, "compute_type": kind}), ("model", {"device": device, "compute_type": "float32"})]
    assert loaded == (["cuda", "cuda"] if device == "cuda" else [])


def test_a_transcriber_built_without_cuda_is_explained(song, monkeypatch, capsys):
    def unsupported(device):
        raise ValueError("This CTranslate2 package was not compiled with CUDA support")

    monkeypatch.setitem(sys.modules, "faster_whisper", SimpleNamespace(WhisperModel=None))
    monkeypatch.setitem(sys.modules, "ctranslate2", SimpleNamespace(get_supported_compute_types=unsupported))
    monkeypatch.setattr(asr, "load_cublas", lambda: None)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    assert cli.main(["transcribe", song]) == 1
    assert "CUDA support; use --device cpu" in capsys.readouterr().err


def test_the_cuda_12_libraries_are_loaded_from_their_package_only_when_none_is_there(monkeypatch):
    loaded = []
    found = set()
    files = [SimpleNamespace(name=name, locate=lambda name=name: Path("package") / name) for name in (*reversed(asr.CUBLAS), "METADATA")]

    def load(name):
        if name in asr.CUBLAS and name not in found:
            raise OSError(name)
        loaded.append(name)

    def absent(name):
        raise asr.metadata.PackageNotFoundError(name)

    monkeypatch.setattr(asr.ctypes, "CDLL", load)
    monkeypatch.setattr(asr.metadata, "files", absent)
    asr.load_cublas()
    assert loaded == []
    monkeypatch.setattr(asr.metadata, "files", lambda name: files)
    asr.load_cublas()
    assert loaded == [str(Path("package") / name) for name in asr.CUBLAS]
    loaded.clear()
    files[1].locate = lambda: asr.CUBLAS[0]
    asr.load_cublas()
    assert loaded == []
    found.update(asr.CUBLAS)
    asr.load_cublas()
    assert loaded == [asr.CUBLAS[-1]]


def test_the_bundled_pronunciations_are_complete():
    phones.cmudict_lexicon.cache_clear()
    lexicon = phones.load_lexicon("cmudict")
    assert len(lexicon) > 120000
    assert lexicon["hello"] == ["HH", "AH0", "L", "OW1"]
    assert not any("(" in word or not sounds for word, sounds in lexicon.items())
