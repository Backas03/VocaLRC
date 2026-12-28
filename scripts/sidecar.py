import argparse
import json
import sys
import threading
import urllib.error
import urllib.request
from pathlib import Path

from vocalrc import songs as catalog
from vocalrc import utf8_console
from vocalrc.sidecar import MAX_UPLOAD, TIMINGS, ModelBackend, StubBackend, create_server, encode_multipart, tone_wav


def post(url, fields, audio):
    content_type, body = encode_multipart(fields, [("file", "tone.wav", audio)])
    request = urllib.request.Request(url, data=body, headers={"Content-Type": content_type}, method="POST")
    with urllib.request.urlopen(request, timeout=30) as response:
        return response.status, response.read().decode("utf-8")


def selftest(server):
    host, port = server.server_address[:2]
    base = f"http://{host}:{port}"
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        audio = tone_wav(3.0)
        with urllib.request.urlopen(base + "/health", timeout=10) as response:
            print("health", response.status, response.read().decode("utf-8"))
        status, plain = post(base + "/v1/audio/transcriptions", {"model": "vocalrc", "response_format": "json"}, audio)
        print("without lyrics", status, plain)
        lyrics = "first line\n\nsecond line\nthird line"
        status, aligned = post(
            base + "/v1/audio/transcriptions",
            {"model": "vocalrc", "response_format": "verbose_json", "lyrics": lyrics, "title": "t", "artist": "a"},
            audio,
        )
        print("with lyrics", status, aligned)
        plain = json.loads(plain)
        aligned = json.loads(aligned)
        assert "text" in plain and "lines" not in plain
        assert len(aligned["lines"]) == 4 and len(aligned["onsets"]) == 4
        assert aligned["onsets"][1] is None and aligned["onsets"][0] == 0.0
        assert {"targets", "language", "phone_error_rate"} <= set(aligned)
        try:
            post(base + "/v1/audio/transcriptions", {"response_format": "bogus"}, audio)
        except urllib.error.HTTPError as error:
            body = json.loads(error.read().decode("utf-8"))
            print("error", error.code, json.dumps(body))
            assert error.code == 400 and body["error"]["type"] == "invalid_request_error"
        else:
            raise AssertionError("bad response_format was accepted")
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=5)
    print("selftest ok")
    return 0


def main(argv=None):
    utf8_console()
    parser = argparse.ArgumentParser()
    parser.add_argument("--model")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8788)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--align-only", action="store_true")
    parser.add_argument("--phone-model")
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--stub", action="store_true")
    parser.add_argument("--selftest", action="store_true")
    parser.add_argument("--max-upload", type=int, default=MAX_UPLOAD)
    parser.add_argument("--timing", choices=TIMINGS, default="lrc")
    args = parser.parse_args(argv)
    if args.batch_size < 1:
        parser.error("--batch-size must be at least 1")
    if args.stub and args.phone_model:
        parser.error("--phone-model needs a real --model, not --stub")
    if args.stub:
        backend = StubBackend()
        name = "stub"
    else:
        if not args.model:
            parser.error("--model is required unless --stub")
        if not args.device.startswith("cpu"):
            from vocalrc.model import gpu_lock_foreign

            if gpu_lock_foreign() and not args.force:
                print("gpu.lock is held by another process; use --force to start anyway", file=sys.stderr)
                return 1
        path = Path(args.model)
        if not path.is_dir():
            path = catalog.MODELS / args.model
        phone = None
        if args.phone_model:
            phone = Path(args.phone_model)
            if not phone.is_dir():
                phone = catalog.MODELS / args.phone_model
        try:
            backend = ModelBackend(path, args.device, args.align_only, args.batch_size, phone)
            if args.timing != "lrc":
                backend.supports(args.timing)
        except ValueError as error:
            print(error, file=sys.stderr)
            return 1
        name = Path(args.model).name
    port = 0 if args.selftest else args.port
    host = "127.0.0.1" if args.selftest else args.host
    server = create_server(backend, host, port, name, args.max_upload, args.timing)
    if args.selftest:
        return selftest(server)
    print(f"sidecar {name} listening on http://{host}:{server.server_address[1]}", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
