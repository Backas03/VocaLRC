import argparse
import sys
from http.client import HTTPException
from pathlib import Path

from vocalrc import utf8_console
from vocalrc.lrc import META_LINE, TIME_TAG, WORD_TAG, parse, plain, render


def read_lyrics(path):
    try:
        text = Path(path).read_text(encoding="utf-8-sig")
    except UnicodeDecodeError as error:
        raise ValueError(f"{path} is not UTF-8 text") from error
    if TIME_TAG.search(text):
        rows = [row for row in text.splitlines() if row.strip() and not META_LINE.match(row)]
        if all(TIME_TAG.search(row) for row in rows):
            text = plain(parse(text))
        else:
            text = "\n".join(WORD_TAG.sub("", TIME_TAG.sub("", row)) for row in rows)
    lines = [line.strip() for line in text.splitlines() if line.strip()]
    if not lines:
        raise ValueError(f"{path} has no lyrics")
    return lines


def read_song(path):
    import soundfile
    import torch
    import torchaudio

    from vocalrc.model import SAMPLE_RATE

    if not Path(path).is_file():
        raise ValueError(f"{path} does not exist")
    try:
        audio, rate = soundfile.read(path, dtype="float32", always_2d=True)
    except soundfile.LibsndfileError as error:
        raise ValueError(f"{path} could not be read; use an MP3, WAV, FLAC or OGG file") from error
    if not len(audio):
        raise ValueError(f"{path} has no sound in it")
    mono = torch.from_numpy(audio.mean(axis=1))
    return torchaudio.functional.resample(mono, rate, SAMPLE_RATE).numpy()


def check_device(device):
    import torch

    if device == "cuda" and not torch.cuda.is_available():
        raise ValueError("PyTorch finds no CUDA GPU; use --device cpu")


def align(song, lyrics, language=None, timing="lrc", words=False, device=None):
    import torch

    from vocalrc.aligner import load_aligner, song_language
    from vocalrc.hub import model_path
    from vocalrc.model import pick_device

    check_device(device)
    lines = read_lyrics(lyrics)
    audio = read_song(song)
    if language is None:
        language = song_language(lines)
        print(f"language: {language} (guessed from the lyrics; --language sets it)", file=sys.stderr)
    model = model_path()
    try:
        aligner = load_aligner(model, pick_device(device), align_only=True)
        timed = aligner.align_lines(audio, lines, language=language, timing=timing, words=words)
    except torch.cuda.OutOfMemoryError as error:
        raise ValueError("the GPU ran out of memory; use --device cpu") from error
    if all(line["onset"] is None for line in timed):
        raise ValueError("no line could be placed; check that the lyrics and the language match the song")
    return [{"text": text, **line} for text, line in zip(lines, timed)]


def transcribe(song, language=None, device=None):
    from vocalrc import transcribe as asr
    from vocalrc.model import pick_device

    check_device(device)
    audio = read_song(song)
    try:
        lines, heard = asr.transcribe(asr.load_transcriber(device), audio, language)
    except RuntimeError as error:
        hint = "; install nvidia-cublas-cu12 or use --device cpu" if "cublas" in str(error) else "; try --device cpu"
        raise ValueError(f"{error}{hint if pick_device(device).type == 'cuda' else ''}") from error
    if language is None:
        print(f"language: {heard} (guessed from the song; --language sets it)", file=sys.stderr)
    if not lines:
        raise ValueError("no lyrics were heard in the song")
    return lines


def run_align(args):
    lines = align(args.song, args.lyrics, args.language, args.timing, args.words, args.device)
    missing = sum(line["onset"] is None for line in lines)
    return render(lines), f"{missing} of {len(lines)} lines could not be placed and have no time" if missing else None


def run_transcribe(args):
    return "\n".join(transcribe(args.song, args.language, args.device)) + "\n", None


def main(argv=None):
    utf8_console()
    parser = argparse.ArgumentParser(prog="vocalrc")
    commands = parser.add_subparsers(dest="command", required=True)
    command = commands.add_parser("align", help="time lyrics to a song and write an LRC file")
    command.add_argument("song", help="MP3, WAV, FLAC or OGG file")
    command.add_argument("lyrics", help="UTF-8 text or LRC file with one lyric line per row")
    command.add_argument("-o", "--output", help="LRC file to write; without it the result is printed")
    command.add_argument("--language", choices=("ja", "ko", "en"), help="language of the song (default: guessed from the lyrics)")
    command.add_argument("--timing", choices=("lrc", "voice"), default="lrc", help="voice marks the moment singing starts; lrc is about 0.2 seconds earlier")
    command.add_argument("--words", action="store_true", help="also write word times")
    command.add_argument("--device", choices=("cuda", "cpu"), help="default: cuda when available")
    command.set_defaults(run=run_align)
    command = commands.add_parser("transcribe", help="write down the lyrics of a song (experimental)")
    command.add_argument("song", help="MP3, WAV, FLAC or OGG file")
    command.add_argument("-o", "--output", help="text file to write; without it the result is printed")
    command.add_argument("--language", choices=("ja", "ko", "en"), help="language of the song (default: guessed from the song)")
    command.add_argument("--device", choices=("cuda", "cpu"), help="default: cuda when available")
    command.set_defaults(run=run_transcribe)
    args = parser.parse_args(argv)
    try:
        if args.output and not Path(args.output).absolute().parent.is_dir():
            raise ValueError(f"{Path(args.output).parent} does not exist")
        text, note = args.run(args)
        if args.output:
            Path(args.output).write_text(text, encoding="utf-8")
    except (OSError, ValueError, HTTPException) as error:
        print(f"vocalrc: {error}", file=sys.stderr)
        return 1
    if not args.output:
        print(text, end="")
    if note:
        print(f"vocalrc: {note}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
