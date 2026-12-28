import ctypes
import sys
from importlib import metadata

from vocalrc import hub
from vocalrc.model import pick_device

BEAMS = 5
LANGUAGE_WINDOWS = 4
CUBLAS = ("cublasLt64_12.dll", "cublas64_12.dll") if sys.platform == "win32" else ("libcublasLt.so.12", "libcublas.so.12")


def load_cublas():
    try:
        ctypes.CDLL(CUBLAS[-1])
        return
    except OSError:
        pass
    try:
        files = {file.name: file for file in metadata.files("nvidia-cublas-cu12") or ()}
    except metadata.PackageNotFoundError:
        return
    for name in CUBLAS:
        if name in files:
            try:
                ctypes.CDLL(str(files[name].locate()))
            except OSError:
                return


def load_transcriber(device=None, path=None, compute_type=None):
    try:
        import ctranslate2
        from faster_whisper import WhisperModel
    except ImportError as error:
        raise ValueError('transcribing needs faster-whisper; install it with pip install "vocalrc[transcribe] @ git+https://github.com/Backas03/VocaLRC"') from error
    kind = pick_device(device).type
    if kind == "cuda":
        load_cublas()
    if compute_type is None:
        try:
            supported = ctranslate2.get_supported_compute_types(kind)
        except ValueError as error:
            raise ValueError(f"{error}; use --device cpu") from error
        compute_type = next((name for name in ("int8_float16", "int8") if name in supported), "auto")
    return WhisperModel(str(path or hub.model_path(hub.TRANSCRIBER)), device=kind, compute_type=compute_type)


def transcribe(model, audio, language=None):
    segments, info = model.transcribe(audio, language=language, beam_size=BEAMS, condition_on_previous_text=False, language_detection_segments=LANGUAGE_WINDOWS)
    lines = [segment.text.strip() for segment in segments]
    return [line for line in lines if line], info.language
