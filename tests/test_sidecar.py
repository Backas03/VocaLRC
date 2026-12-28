import importlib.util
import io
import json
import shutil
import socket
import threading
import time
import urllib.error
import urllib.request
import weakref
from pathlib import Path

import numpy as np
import pytest
import soundfile
import torch

from vocalrc import aligner as aligner_module
from vocalrc import phones
from vocalrc import songs as catalog
from vocalrc.aligner import load_aligner
from vocalrc.sidecar import ApiError, ModelBackend, StubBackend, create_server, decode_audio, encode_multipart, parse_multipart, tone_wav

SCRIPTS = Path(__file__).resolve().parent.parent / "scripts"
SMOKE = ["--smoke", "--batch-size", "2", "--device", "cpu", "--dry-run", "--max-steps", "1", "--head", "deep", "--head-width", "32", "--head-depth", "1"]


class FailingBackend(StubBackend):
    def transcribe(self, audio, title=None, artist=None):
        raise RuntimeError("boom")


class AlignOnlyBackend(StubBackend):
    decoder = False


@pytest.fixture
def serve():
    servers = []

    def start(backend=None, **options):
        server = create_server(backend or StubBackend(), "127.0.0.1", 0, "test-model", **options)
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        servers.append((server, thread))
        return f"http://127.0.0.1:{server.server_address[1]}"

    yield start
    for server, thread in servers:
        server.shutdown()
        server.server_close()
        thread.join(timeout=5)


def post(base, fields, audio=None, raw=None, content_type=None):
    if raw is None:
        files = [("file", "tone.wav", audio)] if audio is not None else []
        content_type, raw = encode_multipart(fields, files)
    request = urllib.request.Request(base + "/v1/audio/transcriptions", data=raw, headers={"Content-Type": content_type}, method="POST")
    try:
        with urllib.request.urlopen(request, timeout=30) as response:
            return response.status, response.headers, response.read()
    except urllib.error.HTTPError as error:
        return error.code, error.headers, error.read()


def get(base, path):
    try:
        with urllib.request.urlopen(base + path, timeout=10) as response:
            return response.status, json.loads(response.read())
    except urllib.error.HTTPError as error:
        return error.code, json.loads(error.read())


def test_multipart_roundtrip_with_binary_and_utf8():
    payload = bytes(range(256)) + b"\r\n--not-a-boundary\r\n"
    content_type, body = encode_multipart({"lyrics": "あ\nい", "title": ""}, [("file", "a.wav", payload)])
    parts = parse_multipart(content_type, body)
    assert parts["file"] == ("a.wav", payload)
    assert parts["lyrics"][0] is None
    assert parts["lyrics"][1].decode("utf-8") == "あ\nい"
    assert parts["title"][1] == b""


def test_multipart_quoted_boundary_and_errors():
    body = b'--b b\r\nContent-Disposition: form-data; name="x"\r\n\r\nv\r\n--b b--\r\n'
    assert parse_multipart('multipart/form-data; boundary="b b"', body)["x"][1] == b"v"
    with pytest.raises(ApiError):
        parse_multipart("application/json", body)
    with pytest.raises(ApiError):
        parse_multipart("multipart/form-data", body)
    with pytest.raises(ApiError):
        parse_multipart("multipart/form-data; boundary=b", b"--b\r\nContent-Disposition: form-data; name=x\r\n\r\nv")


def test_health_and_models(serve):
    base = serve()
    assert get(base, "/health") == (200, {"status": "ok", "model": "test-model"})
    status, models = get(base, "/v1/models")
    assert status == 200 and models["data"][0]["id"] == "test-model"
    status, body = get(base, "/nope")
    assert status == 404 and body["error"]["type"] == "invalid_request_error"


def test_transcribe_json_without_lyrics(serve):
    base = serve()
    status, headers, body = post(base, {"model": "m", "title": "Song"}, tone_wav(2.0))
    assert status == 200
    assert headers["Content-Type"].startswith("application/json")
    payload = json.loads(body)
    assert payload == {"text": "stub transcript Song"}


def test_verbose_json_has_segments(serve):
    base = serve()
    status, _, body = post(base, {"response_format": "verbose_json", "language": "ja"}, tone_wav(2.0))
    payload = json.loads(body)
    assert status == 200
    assert payload["language"] == "ja" and payload["task"] == "transcribe"
    assert payload["duration"] == pytest.approx(2.0)
    segment = payload["segments"][0]
    assert segment["id"] == 0 and segment["end"] == pytest.approx(2.0)
    assert {"seek", "tokens", "avg_logprob", "no_speech_prob"} <= set(segment)
    assert "lines" not in payload


def test_text_format(serve):
    base = serve()
    status, headers, body = post(base, {"response_format": "text"}, tone_wav(1.0))
    assert status == 200
    assert headers["Content-Type"].startswith("text/plain")
    assert body.decode("utf-8") == "stub transcript"


def test_lyrics_lines_and_onsets(serve):
    base = serve()
    lyrics = "あいう\n\nえおか\nきくけ"
    status, _, body = post(base, {"lyrics": lyrics}, tone_wav(3.0))
    payload = json.loads(body)
    assert status == 200
    assert payload["text"] == "stub transcript"
    assert [line["index"] for line in payload["lines"]] == [0, 1, 2, 3]
    assert [line["text"] for line in payload["lines"]] == ["あいう", "", "えおか", "きくけ"]
    assert payload["onsets"] == [0.0, None, 1.0, 2.0]
    blank = payload["lines"][1]
    assert blank["onset"] is None and blank["end"] is None and blank["confidence"] == 0.0
    assert payload["lines"][0]["end"] == pytest.approx(1.0)
    assert payload["lines"][2]["confidence"] == 1.0


def test_lyrics_with_verbose_json_keeps_segments(serve):
    base = serve()
    _, _, body = post(base, {"lyrics": "a\nb", "response_format": "verbose_json"}, tone_wav(2.0))
    payload = json.loads(body)
    assert payload["segments"] and len(payload["lines"]) == 2


def test_lyrics_with_text_format_returns_plain_text(serve):
    base = serve()
    status, _, body = post(base, {"lyrics": "a", "response_format": "text"}, tone_wav(1.0))
    assert status == 200 and body.decode("utf-8") == "stub transcript"


def test_crlf_lyrics(serve):
    base = serve()
    _, _, body = post(base, {"lyrics": "a\r\nb\r\n"}, tone_wav(2.0))
    assert [line["text"] for line in json.loads(body)["lines"]] == ["a", "b"]


def test_aligner_only_model(serve):
    base = serve(AlignOnlyBackend())
    status, _, body = post(base, {"lyrics": "a\nb"}, tone_wav(2.0))
    payload = json.loads(body)
    assert status == 200 and payload["text"] == "" and len(payload["onsets"]) == 2
    status, _, body = post(base, {}, tone_wav(2.0))
    assert status == 400 and "decoder" in json.loads(body)["error"]["message"]


def test_missing_file_is_400(serve):
    base = serve()
    status, _, body = post(base, {"model": "m"})
    assert status == 400
    assert json.loads(body)["error"] == {"message": "missing required parameter: file", "type": "invalid_request_error"}


def test_bad_response_format_is_400(serve):
    base = serve()
    status, _, body = post(base, {"response_format": "srt"}, tone_wav(1.0))
    assert status == 400 and "response_format" in json.loads(body)["error"]["message"]


def test_undecodable_audio_is_400(serve):
    base = serve()
    status, _, body = post(base, {}, b"this is not audio")
    assert status == 400 and "decode" in json.loads(body)["error"]["message"]


def test_non_multipart_is_400(serve):
    base = serve()
    status, _, body = post(base, None, raw=b"{}", content_type="application/json")
    assert status == 400
    assert json.loads(body)["error"]["type"] == "invalid_request_error"


def test_invalid_utf8_lyrics_is_400(serve):
    base = serve()
    status, _, body = post(base, {"lyrics": b"\xff\xfe\x00bad"}, tone_wav(1.0))
    assert status == 400 and "UTF-8" in json.loads(body)["error"]["message"]


def test_upload_limit_is_413(serve):
    base = serve(max_upload=1000)
    status, _, body = post(base, {}, tone_wav(1.0))
    assert status == 413
    assert json.loads(body)["error"]["type"] == "invalid_request_error"


@pytest.mark.parametrize("path, status, extra, pause", [
    ("/v1/audio/transcriptions", 413, "", 0.3), ("/unknown", 404, "", 0.3),
    ("/v1/audio/transcriptions", 413, "Expect: 100-continue\r\n", 0.3), ("/v1/audio/transcriptions", 413, "", 1.5),
])
def test_a_refused_upload_still_gets_its_answer(serve, path, status, extra, pause):
    port = int(serve(max_upload=1000).rsplit(":", 1)[1])
    with socket.create_connection(("127.0.0.1", port), timeout=10) as client:
        client.sendall(f"POST {path} HTTP/1.1\r\nHost: x\r\nContent-Length: 60000\r\n{extra}\r\n".encode() + b"x" * 50000)
        time.sleep(pause)
        client.sendall(b"x" * 10000)
        assert client.recv(65536).startswith(f"HTTP/1.1 {status} ".encode())


def test_backend_failure_is_500_and_server_survives(serve):
    base = serve(FailingBackend())
    status, _, body = post(base, {}, tone_wav(1.0))
    error = json.loads(body)["error"]
    assert status == 500 and error["type"] == "server_error" and "boom" in error["message"]
    assert get(base, "/health")[0] == 200


def test_resamples_other_rates(serve):
    base = serve()
    status, _, body = post(base, {"response_format": "verbose_json"}, tone_wav(2.0, rate=8000))
    assert status == 200 and json.loads(body)["duration"] == pytest.approx(2.0, abs=0.01)


def test_get_on_transcriptions_is_405(serve):
    base = serve()
    status, body = get(base, "/v1/audio/transcriptions")
    assert status == 405 and "error" in body


def load_script(name="sidecar"):
    spec = importlib.util.spec_from_file_location(f"{name}_script", SCRIPTS / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_script_selftest_runs(capsys):
    assert load_script().main(["--stub", "--selftest"]) == 0
    out = capsys.readouterr().out
    assert "without lyrics" in out and "with lyrics" in out and "selftest ok" in out
    assert '"targets": "phone"' in out and '"phone_error_rate": 0.0' in out


def test_script_requires_model_without_stub():
    with pytest.raises(SystemExit):
        load_script().main([])


def test_lyrics_response_reports_the_head_language_and_error_rate(serve):
    base = serve()
    _, _, body = post(base, {"lyrics": "사랑해\n\n국물"}, tone_wav(2.0))
    payload = json.loads(body)
    assert (payload["targets"], payload["language"], payload["phone_error_rate"]) == ("phone", "ko", 0.0)
    assert set(payload) == {"text", "lines", "onsets", "targets", "language", "phone_error_rate", "timing"}
    _, _, body = post(base, {"lyrics": "あいう\nえお"}, tone_wav(2.0))
    assert (json.loads(body)["targets"], json.loads(body)["language"]) == ("kana", "ja")
    _, _, body = post(base, {"lyrics": "love wins all", "response_format": "verbose_json", "language": "ja"}, tone_wav(2.0))
    verbose = json.loads(body)
    assert verbose["language"] == "ja" and verbose["targets"] == "phone" and verbose["phone_error_rate"] == 0.0
    _, _, body = post(base, {"lyrics": "love wins all", "response_format": "verbose_json"}, tone_wav(2.0))
    assert json.loads(body)["language"] == "en"
    _, _, body = post(base, {"response_format": "verbose_json"}, tone_wav(2.0))
    assert json.loads(body)["language"] == "unknown"
    assert "targets" not in json.loads(body) and "phone_error_rate" not in json.loads(body)


def wav_bytes(seconds=6.0, seed=0):
    buffer = io.BytesIO()
    audio = (np.random.default_rng(seed).standard_normal(int(seconds * 16000)) * 0.1).astype("float32")
    soundfile.write(buffer, audio, 16000, format="WAV", subtype="FLOAT")
    return buffer.getvalue()


def strict_json(body):
    def refuse(constant):
        raise ValueError(f"non-standard JSON constant {constant}")

    return json.loads(body, parse_constant=refuse)


class NonFiniteBackend(AlignOnlyBackend):
    def __init__(self, onset=0.0):
        self.onset = onset

    def align_request(self, audio, lines):
        return {"lines": [{"onset": self.onset, "end": 1.0, "confidence": float("nan")} for _ in lines], "targets": "phone", "language": "en", "phone_error_rate": float("inf")}


def test_non_finite_numbers_never_reach_the_json(serve):
    status, _, body = post(serve(NonFiniteBackend()), {"lyrics": "a\nb"}, tone_wav(1.0))
    payload = strict_json(body)
    assert status == 200 and payload["phone_error_rate"] is None
    assert [line["confidence"] for line in payload["lines"]] == [0.0, 0.0]
    status, _, body = post(serve(NonFiniteBackend(float("nan"))), {"lyrics": "a"}, tone_wav(1.0))
    assert status == 500 and strict_json(body)["error"]["type"] == "server_error"


@pytest.fixture(scope="module")
def heads(tmp_path_factory):
    train_joint = load_script("train_joint")
    root = tmp_path_factory.mktemp("heads")
    assert train_joint.main([*SMOKE, "--out", str(root / "ka")]) == 0
    assert train_joint.main([*SMOKE, "--targets", "phone", "--lexicon", "kana", "--out", str(root / "ph_full")]) == 0
    shutil.copytree(root / "ph_full", root / "ph")
    state = torch.load(root / "ph" / "weights.pt", weights_only=True)
    torch.save({key: value for key, value in state.items() if key.startswith(("ctc_body.", "ctc_head."))}, root / "ph" / "weights.pt")
    return root / "ka", root / "ph", root / "ph_full"


@pytest.fixture
def no_cmudict(monkeypatch):
    phones.cmudict_lexicon.cache_clear()
    monkeypatch.setattr(phones, "CMUDICT", Path("absent.dict"))
    yield
    phones.cmudict_lexicon.cache_clear()


def edited(source, target, **changes):
    shutil.copytree(source, target)
    path = target / "joint.json"
    meta = json.loads(path.read_text(encoding="utf-8"))
    meta.update(changes)
    path.write_text(json.dumps(meta, ensure_ascii=False), encoding="utf-8")
    return target


def test_phone_head_shares_the_primary_encoder(heads, monkeypatch, tmp_path):
    from transformers import WhisperForConditionalGeneration

    kana, phone, _ = heads
    built = []
    real = WhisperForConditionalGeneration.__init__

    def counting(self, *args, **kwargs):
        built.append(type(self).__name__)
        real(self, *args, **kwargs)

    monkeypatch.setattr(WhisperForConditionalGeneration, "__init__", counting)
    backend = ModelBackend(kana, align_only=True, batch_size=1, phone_path=phone)
    assert len(built) == 1
    primary, second = backend.aligner.model, backend.phone.model
    assert primary.vocab.kind == "kana" and second.vocab.kind == "phone"
    assert second.whisper is primary.whisper and second.whisper.model.encoder is primary.whisper.model.encoder
    shared = {param.data_ptr() for param in primary.parameters()}
    extra = [param for param in second.parameters() if param.data_ptr() not in shared]
    assert {param.data_ptr() for param in extra} == {param.data_ptr() for param in second.head_parameters()}
    assert sum(param.numel() for param in extra) == sum(param.numel() for param in second.head_parameters())
    head = primary.ctc_head.weight
    assert all(param.dtype == head.dtype and param.device == head.device for param in extra)
    assert backend.phone.dtype == backend.aligner.dtype and backend.phone.batch_size == 1
    assert primary.voice_lead is None and second.voice_lead is None
    led = shutil.copytree(phone, tmp_path / "ph")
    (led / "calibration.json").write_text(json.dumps({"onset_lag": 0.0, "voice_lead": 0.2}), encoding="utf-8")
    assert ModelBackend(kana, align_only=True, batch_size=1, phone_path=led).phone.model.voice_lead == 0.2
    assert backend.heads == {"kana": "ka", "phone": "ph"}
    single = ModelBackend(kana, align_only=True, batch_size=1)
    assert single.phone is None and single.heads == {"kana": "ka"}


def test_requests_route_to_the_kana_or_the_phone_head_by_language(heads):
    kana, phone, _ = heads
    backend = ModelBackend(kana, align_only=True, batch_size=1, phone_path=phone)
    single = ModelBackend(kana, align_only=True, batch_size=1)
    audio = decode_audio(wav_bytes())
    japanese = ["あいうえお", "かきくけこ"]
    korean = ["사랑해 국물", "옷이 좋아"]
    english = ["love wins all", "don't stop"]
    result = backend.align_request(audio, japanese)
    assert (result["targets"], result["language"]) == ("kana", "ja")
    assert result["lines"] == single.align_lines(audio, japanese) == single.align_request(audio, japanese)["lines"]
    assert backend.align_lines(audio, japanese) == result["lines"]
    result = backend.align_request(audio, korean)
    assert (result["targets"], result["language"]) == ("phone", "ko")
    assert result["lines"] == backend.phone.align_lines(audio, korean, language="ko") == backend.align_lines(audio, korean)
    assert backend.align_lines(audio, korean) != backend.aligner.align_lines(audio, korean)
    result = backend.align_request(audio, english)
    assert (result["targets"], result["language"]) == ("phone", "en")
    assert result["lines"] == backend.phone.align_lines(audio, english, language="en")
    assert isinstance(result["phone_error_rate"], float)
    alone = single.align_request(audio, korean)
    assert (alone["targets"], alone["language"]) == ("kana", "ko")
    assert alone["lines"] == single.align_lines(audio, korean)


def test_shared_phone_head_aligns_like_the_phone_checkpoint_on_its_own(heads):
    kana, phone, full = heads
    backend = ModelBackend(kana, align_only=True, batch_size=1, phone_path=phone)
    alone = load_aligner(full, align_only=True, batch_size=1)
    mine = backend.aligner.model.whisper.model.encoder.state_dict()
    theirs = alone.model.whisper.model.encoder.state_dict()
    assert mine.keys() == theirs.keys() and all(torch.equal(mine[key], theirs[key]) for key in mine)
    audio = decode_audio(wav_bytes())
    korean = ["사랑해 국물", "옷이 좋아"]
    result = backend.align_request(audio, korean)
    assert result["targets"] == "phone" and result["phone_error_rate"] is not None
    assert result == alone.align_request(audio, korean)


def test_non_finite_log_probs_still_give_strict_json(heads, serve, monkeypatch):
    kana, *_ = heads
    real = aligner_module.song_log_probs

    def poisoned(*args, **kwargs):
        log_probs = real(*args, **kwargs).clone()
        log_probs[10:30] = float("nan")
        return log_probs

    monkeypatch.setattr(aligner_module, "song_log_probs", poisoned)
    base = serve(ModelBackend(kana, align_only=True, batch_size=1))
    status, _, body = post(base, {"lyrics": "あいうえお\nかきくけこ\nさしすせそ"}, wav_bytes())
    payload = strict_json(body)
    assert status == 200 and len(payload["lines"]) == 3
    assert all(0.0 <= line["confidence"] <= 1.0 for line in payload["lines"])


def test_single_model_response_keeps_its_lines_and_adds_request_facts(heads, serve):
    kana, *_ = heads
    backend = ModelBackend(kana, align_only=True, batch_size=1)
    base = serve(backend)
    wav = wav_bytes()
    status, _, body = post(base, {"lyrics": "あいうえお\n\nかきくけこ"}, wav)
    payload = json.loads(body)
    assert status == 200
    assert set(payload) == {"text", "lines", "onsets", "targets", "language", "phone_error_rate", "timing"}
    texts = ["あいうえお", "かきくけこ"]
    expected = backend.align_lines(decode_audio(wav), texts)
    assert payload["text"] == ""
    assert payload["lines"] == [
        {"index": 0, "text": "あいうえお", "onset": expected[0]["onset"], "end": expected[0]["end"], "confidence": expected[0]["confidence"]},
        {"index": 1, "text": "", "onset": None, "end": None, "confidence": 0.0},
        {"index": 2, "text": "かきくけこ", "onset": expected[1]["onset"], "end": expected[1]["end"], "confidence": expected[1]["confidence"]},
    ]
    assert payload["onsets"] == [expected[0]["onset"], None, expected[1]["onset"]]
    assert (payload["targets"], payload["language"]) == ("kana", "ja")
    assert payload["phone_error_rate"] == round(backend.aligner.align_request(decode_audio(wav), texts)["phone_error_rate"], 4)
    assert get(base, "/health") == (200, {"status": "ok", "model": "test-model", "heads": {"kana": "ka"}})


def test_two_head_service_reports_heads_and_answers_from_the_phone_head(heads, serve):
    kana, phone, _ = heads
    base = serve(ModelBackend(kana, align_only=True, batch_size=1, phone_path=phone))
    assert get(base, "/health") == (200, {"status": "ok", "model": "test-model", "heads": {"kana": "ka", "phone": "ph"}})
    status, models = get(base, "/v1/models")
    assert status == 200 and models["data"][0]["id"] == "test-model" and models["data"][0]["heads"] == {"kana": "ka", "phone": "ph"}
    status, _, body = post(base, {"lyrics": "사랑해 국물\n옷이 좋아"}, wav_bytes())
    payload = json.loads(body)
    assert status == 200 and (payload["targets"], payload["language"]) == ("phone", "ko")
    assert payload["phone_error_rate"] == round(payload["phone_error_rate"], 4)
    status, _, body = post(base, {"lyrics": "あいうえお"}, wav_bytes())
    assert (json.loads(body)["targets"], json.loads(body)["language"]) == ("kana", "ja")


def test_two_heads_are_refused_at_start_up_for_mismatched_checkpoints(heads, tmp_path, no_cmudict, capsys):
    kana, phone, full = heads
    with pytest.raises(ValueError, match="encoder tensors"):
        ModelBackend(kana, align_only=True, phone_path=full)
    with pytest.raises(ValueError, match="alignment head"):
        ModelBackend(edited(kana, tmp_path / "noctc", ctc=False), phone_path=phone)
    with pytest.raises(ValueError, match="alignment head"):
        ModelBackend(kana, align_only=True, phone_path=edited(phone, tmp_path / "phonenoctc", ctc=False))
    with pytest.raises(ValueError, match="not a model directory"):
        ModelBackend(kana, align_only=True, phone_path=tmp_path / "missing")
    with pytest.raises(ValueError, match="kana"):
        ModelBackend(phone, align_only=True, phone_path=phone)
    with pytest.raises(ValueError, match="phone"):
        ModelBackend(kana, align_only=True, phone_path=kana)
    with pytest.raises(ValueError, match="base"):
        ModelBackend(kana, align_only=True, phone_path=edited(phone, tmp_path / "other", base="openai/whisper-small"))
    with pytest.raises(ValueError, match="cmudict"):
        ModelBackend(kana, align_only=True, phone_path=edited(phone, tmp_path / "cmu", lexicon="cmudict"))
    with pytest.raises(ValueError, match="encoder"):
        ModelBackend(kana, align_only=True, phone_path=edited(phone, tmp_path / "top", unfreeze_top=1))
    with pytest.raises(ValueError, match="encoder"):
        ModelBackend(edited(kana, tmp_path / "open", freeze_encoder=False), align_only=True, phone_path=phone)
    assert load_script().main(["--model", str(kana), "--align-only", "--phone-model", str(kana)]) == 1
    assert "phone" in capsys.readouterr().err
    assert load_script().main(["--model", str(kana), "--align-only", "--phone-model", "no-such-phone-model"]) == 1
    err = capsys.readouterr().err
    assert "no-such-phone-model" in err and "not a model directory" in err and "Traceback" not in err
    with pytest.raises(SystemExit):
        load_script().main(["--stub", "--phone-model", str(phone)])
    assert "--phone-model" in capsys.readouterr().err


def test_script_passes_the_phone_model_to_the_backend(monkeypatch, capsys):
    script = load_script()
    seen = []

    class Recording(StubBackend):
        def __init__(self, *args):
            seen.append(args)

    monkeypatch.setattr(script, "ModelBackend", Recording)
    assert script.main(["--model", "primary-x", "--align-only", "--phone-model", "phone-x", "--selftest"]) == 0
    assert seen == [(catalog.MODELS / "primary-x", "cpu", True, 4, catalog.MODELS / "phone-x")]
    assert script.main(["--model", "primary-x", "--selftest"]) == 0
    assert seen[-1] == (catalog.MODELS / "primary-x", "cpu", False, 4, None)


def test_failed_requests_on_either_head_still_release_the_cache(heads, monkeypatch, capsys):
    kana, phone, _ = heads
    backend = ModelBackend(kana, align_only=True, batch_size=1, phone_path=phone)
    held = []
    alive = []

    class Failing:
        def align_request(self, audio, lines, language=None):
            scratch = torch.zeros(4)
            held.append(weakref.ref(scratch))
            raise RuntimeError("out of memory")

    class Working:
        def align_request(self, audio, lines, language=None):
            return {"lines": [{"onset": 0.0}], "targets": "phone", "language": language, "phone_error_rate": 0.5}

    monkeypatch.setattr(torch.cuda, "empty_cache", lambda: alive.append([ref() is not None for ref in held]))
    backend.release = True
    backend.phone = Working()
    assert backend.align_request(None, ["사랑해"])["language"] == "ko"
    assert alive == [[]]
    backend.aligner = Failing()
    with pytest.raises(ApiError) as raised:
        backend.align_request(None, ["あいう"])
    assert raised.value.status == 500 and "RuntimeError: out of memory" in raised.value.message
    assert alive == [[], [False]]
    err = capsys.readouterr().err
    assert "Traceback" in err and "RuntimeError: out of memory" in err
    backend.phone = Failing()
    with pytest.raises(ApiError):
        backend.align_request(None, ["love wins all"])
    assert alive == [[], [False], [False, False]]
    backend.release = False
    with pytest.raises(ApiError):
        backend.align_request(None, ["사랑해"])
    assert len(alive) == 3


def test_a_voice_timing_request_moves_every_onset_later_by_the_calibrated_lead(heads, serve, tmp_path):
    kana, phone = (shutil.copytree(path, tmp_path / path.name) for path in heads[:2])
    for path in (kana, phone):
        (path / "calibration.json").write_text(json.dumps({"onset_lag": -1.0, "voice_lead": 0.23}), encoding="utf-8")
    base = serve(ModelBackend(kana, align_only=True, batch_size=1, phone_path=phone))
    wav = wav_bytes()
    for lyrics in ("あいうえお\nかきくけこ", "love wins all\ndon't stop"):
        status, _, body = post(base, {"lyrics": lyrics}, wav)
        plain = json.loads(body)
        assert status == 200 and plain["timing"] == "lrc"
        status, _, body = post(base, {"lyrics": lyrics, "timing": "lrc"}, wav)
        assert status == 200 and json.loads(body) == plain
        status, _, body = post(base, {"lyrics": lyrics, "timing": "voice"}, wav)
        voiced = json.loads(body)
        assert status == 200 and voiced["timing"] == "voice"
        assert all(onset is not None for onset in plain["onsets"])
        assert [round(late - early, 3) for early, late in zip(plain["onsets"], voiced["onsets"])] == [0.23, 0.23]
        assert [line["confidence"] for line in voiced["lines"]] == [line["confidence"] for line in plain["lines"]]


def test_a_voice_timing_request_is_refused_when_the_head_has_no_lead(heads, serve, tmp_path):
    kana, phone = (shutil.copytree(path, tmp_path / path.name) for path in heads[:2])
    (kana / "calibration.json").write_text(json.dumps({"onset_lag": 0.0, "voice_lead": 0.23}), encoding="utf-8")
    (phone / "calibration.json").write_text(json.dumps({"onset_lag": 0.0}), encoding="utf-8")
    base = serve(ModelBackend(kana, align_only=True, batch_size=1, phone_path=phone))
    status, _, body = post(base, {"lyrics": "love wins all", "timing": "voice"}, wav_bytes())
    assert status == 400 and "voice_lead" in json.loads(body)["error"]["message"]
    status, _, body = post(base, {"lyrics": "あいうえお", "timing": "voice"}, wav_bytes())
    assert status == 200 and json.loads(body)["timing"] == "voice"
    status, _, body = post(base, {"lyrics": "love wins all"}, wav_bytes())
    assert status == 200 and json.loads(body)["timing"] == "lrc"


def test_an_unknown_timing_is_refused(serve):
    from vocalrc import sidecar

    assert sidecar.TIMINGS == aligner_module.TIMINGS
    base = serve(StubBackend())
    status, _, body = post(base, {"lyrics": "one\ntwo", "timing": "word"}, tone_wav())
    assert status == 400 and json.loads(body)["error"]["message"] == "unsupported timing: word"
    status, _, body = post(base, {"lyrics": "one\ntwo", "timing": "voice"}, tone_wav())
    assert status == 200 and json.loads(body)["timing"] == "voice"


def test_the_server_default_timing_applies_when_a_request_names_none(heads, serve, tmp_path):
    kana, phone = (shutil.copytree(path, tmp_path / path.name) for path in heads[:2])
    for path in (kana, phone):
        (path / "calibration.json").write_text(json.dumps({"onset_lag": -1.0, "voice_lead": 0.23}), encoding="utf-8")
    backend = ModelBackend(kana, align_only=True, batch_size=1, phone_path=phone)
    plain, voiced = serve(backend), serve(backend, timing="voice")
    wav = wav_bytes()
    for lyrics in ("あいうえお\nかきくけこ", "love wins all\ndon't stop"):
        early = json.loads(post(plain, {"lyrics": lyrics}, wav)[2])
        late = json.loads(post(voiced, {"lyrics": lyrics}, wav)[2])
        assert (early["timing"], late["timing"]) == ("lrc", "voice")
        assert [round(b - a, 3) for a, b in zip(early["onsets"], late["onsets"])] == [0.23, 0.23]
        assert json.loads(post(voiced, {"lyrics": lyrics, "timing": "lrc"}, wav)[2]) == early
        assert json.loads(post(voiced, {"lyrics": lyrics, "timing": " "}, wav)[2]) == late
    with pytest.raises(ValueError, match="timing must be one of"):
        create_server(StubBackend(), "127.0.0.1", 0, "test-model", timing="word")


def test_the_script_refuses_a_default_voice_timing_a_head_cannot_give(heads, tmp_path, capsys):
    kana, phone = (shutil.copytree(path, tmp_path / path.name) for path in heads[:2])
    (kana / "calibration.json").write_text(json.dumps({"onset_lag": 0.0, "voice_lead": 0.23}), encoding="utf-8")
    (phone / "calibration.json").write_text(json.dumps({"onset_lag": 0.0}), encoding="utf-8")
    script = load_script()
    assert script.main(["--model", str(kana), "--align-only", "--phone-model", str(phone), "--timing", "voice", "--selftest"]) == 1
    assert "voice_lead" in capsys.readouterr().err
    ModelBackend(kana, align_only=True, batch_size=1).supports("voice")
    both = ModelBackend(kana, align_only=True, batch_size=1, phone_path=phone)
    both.supports("lrc")
    with pytest.raises(ValueError, match="voice_lead"):
        both.supports("voice")
