import io
import json
import math
import re
import socket
import threading
import time
import traceback
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import numpy as np
import soundfile

from vocalrc.lrc import render

SAMPLE_RATE = 16000
DRAIN_SECONDS = 5.0
MAX_UPLOAD = 200 * 1024 * 1024
FORMATS = ("json", "verbose_json", "text", "lrc")
TIMINGS = ("lrc", "voice")


class ApiError(Exception):
    def __init__(self, status, message, kind="invalid_request_error"):
        super().__init__(message)
        self.status = status
        self.message = message
        self.kind = kind


def multipart_boundary(content_type):
    found = re.search(r'boundary\s*=\s*(?:"([^"]+)"|([^;\s]+))', content_type or "", re.IGNORECASE)
    if not found or not (content_type or "").lower().lstrip().startswith("multipart/"):
        raise ApiError(400, "Content-Type must be multipart/form-data with a boundary")
    return (found.group(1) or found.group(2)).encode("latin-1")


def disposition_value(header, key):
    found = re.search(r'(?:^|;)\s*' + key + r'\s*=\s*(?:"([^"]*)"|([^;]*))', header, re.IGNORECASE)
    if not found:
        return None
    value = found.group(1) if found.group(1) is not None else found.group(2).strip()
    return value


def parse_multipart(content_type, body):
    boundary = multipart_boundary(content_type)
    delimiter = b"\r\n--" + boundary
    chunks = (b"\r\n" + body).split(delimiter)
    if len(chunks) < 2:
        raise ApiError(400, "malformed multipart body")
    parts = {}
    closed = False
    for chunk in chunks[1:]:
        if chunk.startswith(b"--"):
            closed = True
            break
        chunk = chunk.lstrip(b" \t")
        if not chunk.startswith(b"\r\n"):
            raise ApiError(400, "malformed multipart body")
        head, separator, content = chunk[2:].partition(b"\r\n\r\n")
        if not separator:
            raise ApiError(400, "malformed multipart part")
        headers = {}
        for line in head.decode("utf-8", errors="replace").split("\r\n"):
            name, colon, value = line.partition(":")
            if colon:
                headers[name.strip().lower()] = value.strip()
        disposition = headers.get("content-disposition", "")
        name = disposition_value(disposition, "name")
        if name is None:
            raise ApiError(400, "multipart part without a name")
        parts[name] = (disposition_value(disposition, "filename"), content)
    if not closed:
        raise ApiError(400, "multipart body is not terminated")
    return parts


def encode_multipart(fields, files=()):
    boundary = "vocalrc" + uuid.uuid4().hex
    out = []
    for name, value in fields.items():
        out.append(f'--{boundary}\r\nContent-Disposition: form-data; name="{name}"\r\n\r\n'.encode("utf-8"))
        out.append(value.encode("utf-8") if isinstance(value, str) else value)
        out.append(b"\r\n")
    for name, filename, data in files:
        out.append(
            f'--{boundary}\r\nContent-Disposition: form-data; name="{name}"; filename="{filename}"\r\n'
            "Content-Type: application/octet-stream\r\n\r\n".encode("utf-8")
        )
        out.append(data)
        out.append(b"\r\n")
    out.append(f"--{boundary}--\r\n".encode("ascii"))
    return f"multipart/form-data; boundary={boundary}", b"".join(out)


def decode_audio(data):
    try:
        audio, rate = soundfile.read(io.BytesIO(data), dtype="float32", always_2d=True)
    except (RuntimeError, soundfile.LibsndfileError, ValueError) as error:
        raise ApiError(400, f"could not decode audio: {error}") from error
    audio = audio.mean(axis=1)
    if len(audio) == 0:
        raise ApiError(400, "audio file is empty")
    if rate != SAMPLE_RATE:
        count = max(1, round(len(audio) * SAMPLE_RATE / rate))
        audio = np.interp(np.linspace(0, len(audio) - 1, count), np.arange(len(audio)), audio).astype("float32")
    return audio


def tone_wav(seconds=2.0, rate=SAMPLE_RATE, frequency=440.0):
    times = np.arange(int(seconds * rate)) / rate
    buffer = io.BytesIO()
    soundfile.write(buffer, (0.3 * np.sin(2 * np.pi * frequency * times)).astype("float32"), rate, format="WAV", subtype="PCM_16")
    return buffer.getvalue()


class StubBackend:
    decoder = True

    def transcribe(self, audio, title=None, artist=None):
        seconds = len(audio) / SAMPLE_RATE
        text = "stub transcript"
        if title:
            text += f" {title}"
        return {"text": text, "segments": [{"start": 0.0, "end": seconds, "text": text}]}

    def align_lines(self, audio, lines):
        seconds = len(audio) / SAMPLE_RATE
        count = len(lines)
        result = []
        for index, line in enumerate(lines):
            onset = seconds * index / count
            result.append({"onset": onset, "end": seconds * (index + 1) / count, "confidence": 1.0})
        return result

    def align_request(self, audio, lines, timing="lrc", words=False):
        from vocalrc import phones

        language = phones.infer(lines)
        aligned = self.align_lines(audio, lines)
        if words:
            whole = [{"text": line, "onset": item["onset"], "end": item["end"]} for item, line in zip(aligned, lines)]
            aligned = [{**item, "words": [{**word, "letters": [word]}]} for item, word in zip(aligned, whole)]
        return {"lines": aligned, "targets": "kana" if language == "ja" else "phone", "language": language, "phone_error_rate": 0.0}


class ModelBackend:
    def __init__(self, path, device="cpu", align_only=False, batch_size=4, phone_path=None):
        from vocalrc.aligner import check_pair, load_aligner, share_encoder

        self.aligner = None
        self.phone = None
        self.joint = None
        self.release = False
        if phone_path is not None:
            check_pair(path, phone_path)
        if align_only:
            import torch

            self.aligner = load_aligner(path, device=device, align_only=True, batch_size=batch_size)
            self.decoder = False
            self.release = torch.device(device).type == "cuda"
        else:
            if (Path(path) / "joint.json").is_file():
                from vocalrc.joint import JointModel

                self.joint = JointModel.load(path, device)
            if self.joint is None or self.joint.ctc_trained:
                self.aligner = load_aligner(path, device=device, batch_size=batch_size)
            self.decoder = self.joint is not None
        self.heads = {} if self.aligner is None else {self.aligner.vocab.kind: Path(path).name}
        self.voice = self.aligner is not None and self.aligner.voice is not None
        if phone_path is not None:
            self.phone = share_encoder(phone_path, self.aligner)
            self.heads["phone"] = Path(phone_path).name

    def transcribe(self, audio, title=None, artist=None):
        return self.joint.transcribe(audio, title=title, artist=artist)

    def route(self, lines):
        if self.phone is not None:
            from vocalrc import phones

            language = phones.infer(lines)
            if language != "ja":
                return self.phone, {"language": language}
        return self.aligner, {}

    def align_lines(self, audio, lines):
        def work():
            aligner, options = self.route(lines)
            return aligner.align_lines(audio, lines, **options)

        return self.guarded(work)

    def align_request(self, audio, lines, timing="lrc", words=False):
        def work():
            aligner, options = self.route(lines)
            if timing != "lrc":
                options = {**options, "timing": timing}
            if words:
                options = {**options, "words": True}
            return aligner.align_request(audio, lines, **options)

        self.check_timing(lines, timing)
        return self.guarded(work)

    def check_timing(self, lines, timing):
        if timing == "lrc" or self.aligner is None:
            return
        from vocalrc.aligner import timed_lag

        try:
            timed_lag(self.route(lines)[0].model, timing)
        except ValueError as error:
            raise ApiError(400, str(error)) from error

    def supports(self, timing):
        from vocalrc.aligner import timed_lag

        for aligner in (self.aligner, self.phone):
            if aligner is not None:
                timed_lag(aligner.model, timing)

    def guarded(self, work):
        if self.aligner is None:
            raise ApiError(400, "this model has no alignment head; send the audio without lyrics")
        failure = None
        result = None
        try:
            result = work()
        except Exception as error:
            traceback.print_exc()
            failure = f"{type(error).__name__}: {error}"
        if self.release:
            import gc

            import torch

            if failure is not None:
                gc.collect()
            torch.cuda.empty_cache()
        if failure is not None:
            raise ApiError(500, failure, "server_error")
        return result


def number_or_none(value):
    return None if value is None else float(value)


def normalize_segments(segments):
    out = []
    for index, segment in enumerate(segments or []):
        out.append(
            {
                "id": index,
                "seek": 0,
                "start": float(segment.get("start", 0.0)),
                "end": float(segment.get("end", 0.0)),
                "text": segment.get("text", ""),
                "tokens": list(segment.get("tokens", [])),
                "temperature": float(segment.get("temperature", 0.0)),
                "avg_logprob": float(segment.get("avg_logprob", 0.0)),
                "compression_ratio": float(segment.get("compression_ratio", 0.0)),
                "no_speech_prob": float(segment.get("no_speech_prob", 0.0)),
            }
        )
    return out


def align_input_lines(backend, audio, lyric_lines, timing="lrc", words=False):
    positions = [index for index, line in enumerate(lyric_lines) if line.strip()]
    options = {} if timing == "lrc" else {"timing": timing}
    if words:
        options["words"] = True
    request = backend.align_request(audio, [lyric_lines[index].strip() for index in positions], **options) if positions else {"lines": []}
    aligned = request["lines"]
    if len(aligned) != len(positions):
        raise ApiError(500, "aligner returned a different number of lines", "server_error")
    by_index = dict(zip(positions, aligned))
    lines = []
    for index, text in enumerate(lyric_lines):
        item = by_index.get(index) or {}
        confidence = float(item.get("confidence") or 0.0)
        lines.append(
            {
                "index": index,
                "text": text,
                "onset": number_or_none(item.get("onset")),
                "end": number_or_none(item.get("end")),
                "confidence": confidence if math.isfinite(confidence) else 0.0,
                **({"words": item.get("words") or []} if words else {}),
            }
        )
    rate = request.get("phone_error_rate")
    rate = None if rate is None or not math.isfinite(rate) else round(float(rate), 4)
    facts = {"targets": request.get("targets"), "language": request.get("language"), "phone_error_rate": rate, "timing": timing}
    return lines, facts


class Service:
    def __init__(self, backend, model_name="vocalrc", max_upload=MAX_UPLOAD, timing="lrc"):
        if timing not in TIMINGS:
            raise ValueError(f"timing must be one of {', '.join(TIMINGS)}, not {timing}")
        self.backend = backend
        self.model_name = model_name
        self.max_upload = max_upload
        self.timing = timing
        self.lock = threading.Lock()
        self.created = int(time.time())

    def with_heads(self, payload):
        heads = getattr(self.backend, "heads", None)
        if heads is not None:
            payload["heads"] = dict(heads)
        return payload

    def health(self):
        voice = {"voice": True} if getattr(self.backend, "voice", False) else {}
        return self.with_heads({"status": "ok", "model": self.model_name, **voice})

    def models(self):
        return {"object": "list", "data": [self.with_heads({"id": self.model_name, "object": "model", "created": self.created, "owned_by": "vocalrc"})]}

    def transcriptions(self, content_type, body):
        parts = parse_multipart(content_type, body)

        def text_field(name):
            if name not in parts:
                return None
            try:
                value = parts[name][1].decode("utf-8")
            except UnicodeDecodeError as error:
                raise ApiError(400, f"{name} must be UTF-8") from error
            return value

        if "file" not in parts or not parts["file"][1]:
            raise ApiError(400, "missing required parameter: file")
        response_format = (text_field("response_format") or "json").strip()
        if response_format not in FORMATS:
            raise ApiError(400, f"unsupported response_format: {response_format}")
        language = (text_field("language") or "").strip() or None
        title = (text_field("title") or "").strip() or None
        artist = (text_field("artist") or "").strip() or None
        timing = (text_field("timing") or "").strip() or self.timing
        if timing not in TIMINGS:
            raise ApiError(400, f"unsupported timing: {timing}")
        words = (text_field("words") or "false").strip().lower()
        if words not in ("true", "false"):
            raise ApiError(400, f"words must be true or false, not {words}")
        lyrics = text_field("lyrics")
        lyric_lines = lyrics.splitlines() if lyrics is not None else []
        has_lyrics = any(line.strip() for line in lyric_lines)
        decoder = getattr(self.backend, "decoder", True)
        if not has_lyrics and not decoder:
            raise ApiError(400, "this model has no decoder; send lyrics to align instead")
        if response_format == "lrc" and not has_lyrics:
            raise ApiError(400, "response_format lrc needs lyrics")
        audio = decode_audio(parts["file"][1])
        result = {"text": "", "segments": []}
        lines = None
        facts = {}
        with self.lock:
            try:
                if has_lyrics:
                    lines, facts = align_input_lines(self.backend, audio, lyric_lines, timing, words == "true")
                if decoder and response_format != "lrc":
                    result = self.backend.transcribe(audio, title, artist)
            except ApiError:
                raise
            except Exception as error:
                raise ApiError(500, f"{type(error).__name__}: {error}", "server_error") from error
        text = result.get("text", "")
        if response_format == "text":
            return "text/plain; charset=utf-8", text.encode("utf-8")
        if response_format == "lrc":
            return "text/plain; charset=utf-8", render(lines).encode("utf-8")
        payload = {"text": text}
        if response_format == "verbose_json":
            payload = {
                "task": "transcribe",
                "language": language or facts.get("language") or "unknown",
                "duration": len(audio) / SAMPLE_RATE,
                "text": text,
                "segments": normalize_segments(result.get("segments")),
            }
        if lines is not None:
            payload["lines"] = lines
            payload["onsets"] = [line["onset"] for line in lines]
            for key, value in facts.items():
                payload.setdefault(key, value)
        return "application/json; charset=utf-8", json.dumps(payload, ensure_ascii=False, allow_nan=False).encode("utf-8")


def make_handler(service):
    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"
        server_version = "vocalrc-sidecar"
        unread = False

        def log_message(self, format, *args):
            pass

        def finish(self):
            if self.unread:
                self.drain()
            super().finish()

        def drain(self):
            deadline = time.monotonic() + DRAIN_SECONDS
            try:
                self.connection.shutdown(socket.SHUT_WR)
                while (left := deadline - time.monotonic()) > 0:
                    self.connection.settimeout(left)
                    if not self.connection.recv(65536):
                        break
            except OSError:
                pass

        def send_body(self, status, content_type, data, close=False):
            self.send_response(status)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(data)))
            if close:
                self.send_header("Connection", "close")
                self.close_connection = True
            self.end_headers()
            self.wfile.write(data)

        def send_json(self, status, payload, close=False):
            self.send_body(status, "application/json; charset=utf-8", json.dumps(payload, ensure_ascii=False, allow_nan=False).encode("utf-8"), close)

        def send_error_json(self, error, close=False):
            self.send_json(error.status, {"error": {"message": error.message, "type": error.kind}}, close)

        def declared_length(self):
            raw = self.headers.get("Content-Length")
            if raw is None:
                raise ApiError(400, "Content-Length header is required")
            try:
                length = int(raw)
            except ValueError:
                raise ApiError(400, "invalid Content-Length") from None
            if length < 0:
                raise ApiError(400, "invalid Content-Length")
            if length > service.max_upload:
                raise ApiError(413, f"upload exceeds {service.max_upload} bytes")
            return length

        def handle_expect_100(self):
            try:
                self.declared_length()
            except ApiError as error:
                self.unread = True
                self.send_error_json(error, close=True)
                return False
            return super().handle_expect_100()

        def route(self):
            return self.path.split("?", 1)[0].rstrip("/") or "/"

        def do_GET(self):
            path = self.route()
            if path == "/health":
                self.send_json(200, service.health())
            elif path == "/v1/models":
                self.send_json(200, service.models())
            elif path == "/v1/audio/transcriptions":
                self.send_error_json(ApiError(405, "use POST"))
            else:
                self.send_error_json(ApiError(404, f"unknown path: {path}"))

        def do_POST(self):
            path = self.route()
            self.unread = True
            if path != "/v1/audio/transcriptions":
                self.send_error_json(ApiError(404, f"unknown path: {path}"), close=True)
                return
            close = True
            try:
                length = self.declared_length()
                body = self.rfile.read(length)
                self.unread = False
                close = False
                if len(body) != length:
                    raise ApiError(400, "request body is truncated")
                content_type, data = service.transcriptions(self.headers.get("Content-Type"), body)
                self.send_body(200, content_type, data)
            except ApiError as error:
                self.send_error_json(error, close=close or error.status >= 500)
            except Exception as error:
                self.send_error_json(ApiError(500, f"{type(error).__name__}: {error}", "server_error"), close=True)

    return Handler


def create_server(backend, host="127.0.0.1", port=8788, model_name="vocalrc", max_upload=MAX_UPLOAD, timing="lrc"):
    service = Service(backend, model_name, max_upload, timing)
    server = ThreadingHTTPServer((host, port), make_handler(service))
    server.daemon_threads = True
    return server
