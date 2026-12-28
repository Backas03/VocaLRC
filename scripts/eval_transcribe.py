import argparse
import json
import statistics
from pathlib import Path

from vocalrc import line_eval, lrc
from vocalrc import songs as catalog
from vocalrc import utf8_console
from vocalrc.aligner import read_audio
from vocalrc.metrics import cer, kana_cer
from vocalrc.transcribe import load_transcriber, transcribe


def score(model, song, language):
    lines, _ = transcribe(model, read_audio(catalog.audio_path(song)), language)
    reference = lrc.plain(catalog.lines(song))
    text = "\n".join(lines)
    return {"song": song["id"], "cer": cer(reference, text), "kana_cer": kana_cer(reference, text) if language == "ja" else None, "text": text}


def main(argv=None):
    utf8_console()
    parser = argparse.ArgumentParser()
    parser.add_argument("model", help="folder in models/, or a Whisper model name of faster-whisper")
    parser.add_argument("--sets", nargs="+", default=["ja", "ja2", "ko", "en"])
    parser.add_argument("--device")
    parser.add_argument("--compute-type", help="CTranslate2 number format (default: int8)")
    args = parser.parse_args(argv)
    local = catalog.MODELS / args.model
    model = load_transcriber(args.device, local if local.is_dir() else args.model, args.compute_type)
    out = Path(catalog.RESULTS) / "eval_transcribe"
    out.mkdir(parents=True, exist_ok=True)
    target = out / f"{'-'.join(filter(None, (Path(args.model).name, args.compute_type)))}.json"
    results = json.loads(target.read_text(encoding="utf-8")) if target.is_file() else {}
    for name, songs in line_eval.eval_sets(args.sets).items():
        rows = results[name] = [score(model, song, song["language"]) for song in songs]
        shown = [f"CER {100 * statistics.fmean(row['cer'] for row in rows):.1f}"]
        if rows[0]["kana_cer"] is not None:
            shown.append(f"kana CER {100 * statistics.fmean(row['kana_cer'] for row in rows):.1f}")
        print(name, len(rows), "songs,", ", ".join(shown), flush=True)
        target.write_text(json.dumps(results, ensure_ascii=False, indent=1), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
