import argparse
import json
from pathlib import Path

from vocalrc import corpus, line_eval, utf8_console
from vocalrc import songs as catalog
from vocalrc.model import gpu_lock_foreign

ONSETS = catalog.RESULTS / "eval_lines"
DEVICE = "cuda"


def fingerprint(models):
    prints = {}
    for model in models:
        folder = catalog.MODELS / model
        if not folder.is_dir():
            raise ValueError(f"{folder} is not a model directory")
        files = sorted(path for path in folder.rglob("*") if path.is_file())
        prints[model] = [[path.relative_to(folder).as_posix(), path.stat().st_size, path.stat().st_mtime_ns] for path in files]
    return prints


def aligners(model, phone_model):
    from vocalrc.aligner import check_pair, load_aligner, share_encoder

    if phone_model:
        check_pair(catalog.MODELS / model, catalog.MODELS / phone_model)
    primary = load_aligner(catalog.MODELS / model, DEVICE, align_only=True, batch_size=1)
    phone = share_encoder(catalog.MODELS / phone_model, primary) if phone_model else None
    return lambda language: primary if phone is None or language == "ja" else phone


def align(todo, saved, pick, path, timing="lrc"):
    from vocalrc.aligner import read_audio, timed_lag

    for language in sorted({line_eval.spoken(name) for name, _ in todo}):
        timed_lag(pick(language).model, timing)
    for name, song in todo:
        language = line_eval.spoken(name)
        texts = [line.text for line in line_eval.sung(song)]
        spans = pick(language).align_lines(read_audio(catalog.audio_path(song)), texts, language=language, timing=timing)
        onsets = [span["onset"] for span in spans]
        saved["onsets"][song["id"]] = onsets
        corpus.write_atomic(path, json.dumps(saved) + "\n")
        print(f"{name} {song['id']}: placed {sum(onset is not None for onset in onsets)}/{len(texts)}")


def shown(name, row):
    return f"{name:<8} songs {row['songs']:>3} lines {row['lines']:>5} placed {row['placed']:>5} median {row['median']} within03 {row['within03']} over1 {row['over1']}"


def main(argv=None):
    utf8_console()
    parser = argparse.ArgumentParser()
    parser.add_argument("model")
    parser.add_argument("--phone-model")
    parser.add_argument("--languages", "--sets", nargs="+", choices=line_eval.NAMES, default=list(line_eval.LANGUAGES))
    parser.add_argument("--flags", default=str(line_eval.FLAGS))
    parser.add_argument("--picks", default=str(line_eval.PICKS))
    parser.add_argument("--onsets")
    parser.add_argument("--timing", choices=("lrc", "voice"), default="lrc")
    parser.add_argument("--redo", action="store_true")
    args = parser.parse_args(argv)
    if args.onsets and args.redo:
        parser.error("--redo realigns with the model, so it cannot be used with --onsets")
    if args.onsets and args.timing != "lrc":
        parser.error("--timing realigns with the model, so it cannot be used with --onsets")
    name = args.model + (f"__{args.phone_model}" if args.phone_model else "") + ("" if args.timing == "lrc" else f"@{args.timing}")
    flags = json.loads(Path(args.flags).read_text(encoding="utf-8"))
    uncovered = [language for language in args.languages if language in line_eval.LANGUAGES and language not in flags["rule"]["languages"]]
    if uncovered:
        print(f"{args.flags} does not cover {', '.join(uncovered)}")
        return 1
    witness_models = [model for model in (args.model, args.phone_model) if model in flags["witnesses"]]
    if witness_models:
        print(f"warning: {', '.join(witness_models)} is a witness of {args.flags}, so its clean score favours it")
    absent = [name for name in args.languages if not Path(line_eval.SETS[name]).is_file()]
    if absent:
        print(f"no song list for {', '.join(absent)}: {', '.join(str(line_eval.SETS[name]) for name in absent)}")
        return 1
    sets = line_eval.eval_sets(args.languages)
    if args.onsets:
        source = Path(args.onsets)
        current = None
        onsets = line_eval.read_onsets(source)
    else:
        source = ONSETS / f"{name}.json"
        current = fingerprint([model for model in (args.model, args.phone_model) if model])
        saved = json.loads(source.read_text(encoding="utf-8")) if source.is_file() else {"fingerprint": current, "onsets": {}}
        if saved.get("fingerprint") != current:
            if not args.redo:
                print(f"{source} was aligned with other model files; pass --redo to realign")
                return 1
            saved = {"fingerprint": current, "onsets": {}}
        onsets = saved["onsets"]
        if args.redo:
            for members in sets.values():
                for song in members:
                    onsets.pop(song["id"], None)
        todo = [(language, song) for language, members in sets.items() for song in members if song["id"] not in onsets]
        if todo:
            if gpu_lock_foreign():
                print("gpu lock held by another process; nothing aligned")
                return 1
            align(todo, saved, aligners(args.model, args.phone_model), source, args.timing)
    results = {}
    picks = line_eval.read_picks(args.picks)
    for language, members in sets.items():
        references = {song["id"]: [line.start for line in line_eval.sung(song)] for song in members}
        covered = language in flags["rule"]["languages"]
        scored = line_eval.score(onsets, references, flags["songs"], flags["lines"]) if covered else line_eval.score(onsets, references)
        results[language] = scored if covered else {key: scored[key] for key in ("absolute", "level", "lag", "raw")}
        print(language, shown("absolute", scored["absolute"]), "lag", scored["lag"])
        print(language, shown("level", scored["level"]))
        print(language, shown("raw", scored["raw"]))
        if covered:
            print(language, shown("clean", scored["clean"]), "flagged", scored["flagged"])
        reviewed = sum(len(picks.get(song["id"], {})) for song in members)
        if reviewed:
            fixed = {song["id"]: line_eval.corrected(song["id"], line_eval.sung(song), picks) for song in members}
            checked = line_eval.score(onsets, {song: reference for song, (reference, _) in fixed.items()}, {song: dropped for song, (_, dropped) in fixed.items()})
            unseen = sum(str(index) not in picks.get(song, {}) for song, reference in references.items() for index in line_eval.disputed(reference, onsets[song]))
            results[language] |= {"checked": checked["clean"], "reviewed": reviewed, "unreviewed": unseen}
            print(language, shown("checked", checked["clean"]), "reviewed", reviewed, "disputed but not reviewed", unseen)
    chosen = "" if list(args.languages) == list(line_eval.LANGUAGES) else "-" + "+".join(args.languages)
    path = corpus.write_report(
        f"eval_lines-{name}" + ("-onsets" if args.onsets else "") + chosen,
        {
            "model": args.model,
            "phone_model": args.phone_model,
            "timing": args.timing,
            "source": str(source),
            "fingerprint": current,
            "flags": str(args.flags),
            "rule": flags["rule"],
            "witnesses": flags["witnesses"],
            "witness_models": witness_models,
            "languages": results,
        },
    )
    print(f"wrote {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
