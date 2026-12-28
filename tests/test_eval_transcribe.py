import importlib.util
import json
from pathlib import Path
from types import SimpleNamespace

from vocalrc import line_eval, lrc
from vocalrc import songs as catalog
from vocalrc.metrics import cer, kana_cer

SCRIPT = Path(__file__).resolve().parent.parent / "scripts" / "eval_transcribe.py"
spec = importlib.util.spec_from_file_location("eval_transcribe", SCRIPT)
eval_transcribe = importlib.util.module_from_spec(spec)
spec.loader.exec_module(eval_transcribe)


def test_error_rates_ignore_spacing_and_spelling():
    assert cer("아침 해", "아침해") == 0
    assert cer("朝日", "あさひ") == 1.5
    assert kana_cer("朝日", "あさひ") == 0
    assert cer("", "a") is None


def test_every_song_counts_equally(tmp_path, monkeypatch, capsys):
    songs = [{"id": "short", "language": "ko"}, {"id": "long", "language": "ko"}]
    references = {"short": ["아침"], "long": ["저녁 하늘", "푸른 바다"]}
    heard = {"short": ["아침"], "long": ["저녁 하늘"]}
    opened = []

    class Model:
        def transcribe(self, audio, language, **options):
            assert language == "ko"
            return [SimpleNamespace(text=line) for line in heard[audio]], SimpleNamespace(language=language)

    monkeypatch.setattr(catalog, "MODELS", tmp_path)
    monkeypatch.setattr(catalog, "RESULTS", tmp_path / "results")
    monkeypatch.setattr(catalog, "audio_path", lambda song: song["id"])
    monkeypatch.setattr(catalog, "lines", lambda song: [lrc.Line(float(index), text) for index, text in enumerate(references[song["id"]])])
    monkeypatch.setattr(line_eval, "eval_sets", lambda names: {name: songs for name in names})
    monkeypatch.setattr(eval_transcribe, "read_audio", lambda path: path)
    monkeypatch.setattr(eval_transcribe, "load_transcriber", lambda device, path, compute_type: opened.append((device, path, compute_type)) or Model())
    (tmp_path / "local").mkdir()
    assert eval_transcribe.main(["local", "--sets", "ko"]) == 0
    assert capsys.readouterr().out == "ko 2 songs, CER 25.0\n"
    assert opened == [(None, tmp_path / "local", None)]
    rows = json.loads((tmp_path / "results" / "eval_transcribe" / "local.json").read_text(encoding="utf-8"))["ko"]
    assert [row["cer"] for row in rows] == [0, 0.5]
    assert eval_transcribe.main(["local", "--sets", "en"]) == 0
    kept = json.loads((tmp_path / "results" / "eval_transcribe" / "local.json").read_text(encoding="utf-8"))
    assert sorted(kept) == ["en", "ko"] and kept["ko"] == rows
    assert eval_transcribe.main(["large-v3", "--sets", "ko", "--device", "cpu", "--compute-type", "float32"]) == 0
    assert opened[-1] == ("cpu", "large-v3", "float32")
    assert (tmp_path / "results" / "eval_transcribe" / "large-v3-float32.json").is_file()
