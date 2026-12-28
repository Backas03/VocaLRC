import argparse
import csv
import json
import statistics
from pathlib import Path

from vocalrc import corpus, line_eval, utf8_console
from vocalrc import songs as catalog
from vocalrc.model import gpu_lock_foreign

SOURCE = "JamendoLyrics "
WITHIN = (0.1, 0.2, 0.3, 0.5, 1.0)


def rows(path):
    with open(path, encoding="utf-8", newline="") as source:
        return list(csv.DictReader(source))


def errors(aligner, song, annotations):
    name = song["source"].removeprefix(SOURCE)
    lines = [row["lyrics_line"] for row in rows(annotations / "lines" / f"{name}.csv")]
    timed = rows(annotations / "words" / f"{name}.csv")
    if sum(len(line.split()) for line in lines) != len(timed):
        raise ValueError(f"{name}: the word times do not match the lyrics")
    aligned = aligner.align_lines(catalog.audio_path(song), lines, language="en", timing="voice", words=True)
    out = []
    position = 0
    for line, result in zip(lines, aligned):
        first = position
        position += len(line.split())
        for word in result["words"]:
            truth = timed[first]
            last = timed[first + len(word["text"].split()) - 1]
            out.append((word["onset"] - float(truth["word_start"]), word["end"] - float(last["word_end"])))
            first += len(word["text"].split())
    return out, len(timed)


def summary(values, count):
    if not values:
        return {"words": count, "placed": 0}
    sizes = [abs(value) for value in values]
    row = {"words": count, "placed": len(values), "offset": round(statistics.median(values), 3), "median": round(statistics.median(sizes), 3)}
    return row | {f"within{limit}": round(100 * sum(size <= limit for size in sizes) / count, 1) for limit in WITHIN}


def main(argv=None):
    utf8_console()
    parser = argparse.ArgumentParser()
    parser.add_argument("model")
    parser.add_argument("--annotations", type=Path, default=catalog.DATA.parent / "jamendo" / "annotations")
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args(argv)
    if args.device == "cuda" and gpu_lock_foreign():
        print("gpu lock held by another process; nothing aligned")
        return 1
    from vocalrc.aligner import load_aligner

    aligner = load_aligner(catalog.MODELS / args.model, args.device, align_only=True, batch_size=1)
    found = []
    total = 0
    for song in line_eval.eval_sets(["jamendo"])["jamendo"]:
        errs, count = errors(aligner, song, args.annotations)
        found += errs
        total += count
        print(f"{song['id']}: within 0.3 s {100 * sum(abs(onset) <= 0.3 for onset, _ in errs) / count:.1f} %")
    results = {"onset": summary([onset for onset, _ in found], total), "end": summary([end for _, end in found], total)}
    for name, row in results.items():
        print(name, json.dumps(row))
    print(f"wrote {corpus.write_report(f'eval_words-{args.model}', {'model': args.model, **results})}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
