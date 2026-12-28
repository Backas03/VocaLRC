import argparse
import hashlib
import json
import math
import os
import random
import sys
import time
from functools import partial
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from vocalrc import corpus
from vocalrc import utf8_console
from vocalrc.dataset import read_shards
from vocalrc.joint import JOINT, JointDataset, JointModel, cross_attention, joint_collate, segment_context
from vocalrc.model import BASE, LEXICONS, META, SAMPLE_RATE, TARGETS, WEIGHTS, Vocab, autocast, gpu_lock_foreign, pick_device, tiny_config

STATE = "train_state.pt"
SMOKE_SONGS = [["あいうえお", "かきくけこ", "さしすせそ"], ["たちつてと", "なにぬねの", "はひふへほ"], ["まみむめも", "やゆよ"]]
SMOKE_ML = [("ko", ["사랑해 국물", "옷이 좋아"]), ("en", ["love wins all", "don't stop"])]


def smoke_records(multilingual=False):
    records = []
    for song, lines in enumerate(SMOKE_SONGS):
        for index, text in enumerate(lines):
            records.append({"id": f"vsmoke{song}:{index}", "audio": "synthetic", "start": 0.0, "end": 2.0 + index, "text": text, "kana": text, "parts": [[0.0, 2.0 + index, text]], "phonemes": "", "split": "train"})
    if not multilingual:
        return records
    for record in records:
        record["language"] = "ja"
    for song, (language, lines) in enumerate(SMOKE_ML, len(SMOKE_SONGS)):
        for index, text in enumerate(lines):
            records.append({"id": f"vsmoke{song}:{index}", "audio": "synthetic", "start": 0.0, "end": 2.0 + index, "text": text, "kana": text, "parts": [[0.0, 2.0 + index, text]], "phonemes": "", "language": language, "split": "train"})
    return records


def smoke_manifest():
    return {f"vsmoke{song}": {"id": f"vsmoke{song}", "title": f"曲{song}", "artist": f"P{song}"} for song in range(len(SMOKE_SONGS))}


def smoke_reader(record):
    seed = int.from_bytes(hashlib.sha1(record["id"].encode()).digest()[:4], "little")
    count = int(round((record["end"] - record["start"]) * SAMPLE_RATE))
    return (np.random.default_rng(seed).standard_normal(count) * 0.1).astype("float32")


def epoch_batches(count, batch_size, seed, epoch, weights=None):
    order = list(range(count)) if weights is None else [index for index in range(count) for _ in range(weights[index])]
    count = len(order)
    random.Random(seed + epoch).shuffle(order)
    full = [order[i : i + batch_size] for i in range(0, count - batch_size + 1, batch_size)]
    return full or [order]


def save_checkpoint(model, optimizer, scheduler, step, out, sources=None):
    out.mkdir(parents=True, exist_ok=True)
    model.save(out)
    temp = out / (STATE + ".tmp")
    state = {"optimizer": optimizer.state_dict(), "scheduler": scheduler.state_dict(), "step": step, "rng": torch.get_rng_state()}
    if sources is not None:
        state["sources"] = sources
    torch.save(state, temp)
    os.replace(temp, out / STATE)


def read_sources(directories, repeats):
    records = []
    weights = {}
    origin = {}
    for directory, times in zip(directories, repeats):
        for record in read_shards(directory):
            if record["id"] in origin:
                raise ValueError(f"row {record['id']} is in both {origin[record['id']]} and {directory}")
            origin[record["id"]] = directory
            weights[record["id"]] = times
            records.append(record)
    return records, weights


def checkpoint_meta(directory):
    for name in (JOINT, META):
        path = Path(directory) / name
        if path.is_file():
            return json.loads(path.read_text(encoding="utf-8"))
    raise ValueError(f"{directory} has no {JOINT} or {META}")


def trained_encoder(meta, keys):
    layers = meta["config"]["encoder_layers"]
    top = meta.get("unfreeze_top", 0)
    if top:
        prefixes = tuple(f"whisper.model.encoder.layers.{index}." for index in range(layers - top, layers)) + ("whisper.model.encoder.layer_norm.",)
    elif not meta.get("freeze_encoder", True) and not meta.get("ctc_only", False):
        prefixes = ("whisper.model.encoder.",)
    else:
        return set()
    return {key for key in keys if key.startswith(prefixes)}


def init_from(model, directory):
    path = Path(directory) / WEIGHTS
    if not path.is_file():
        raise ValueError(f"{directory} has no {WEIGHTS}")
    meta = checkpoint_meta(directory)
    state = torch.load(path, map_location="cpu", weights_only=True)
    trainable = {name for name, param in model.named_parameters() if param.requires_grad}
    blocked = sorted(trained_encoder(meta, state) - trainable)
    if blocked:
        option = f"--unfreeze-top {meta['unfreeze_top']}" if meta.get("unfreeze_top") else "--no-freeze-encoder"
        raise ValueError(f"{directory} trained {len(blocked)} encoder tensors that this run keeps frozen (e.g. {blocked[0]}): pass {option}")
    same_vocab = meta["chars"] == model.vocab.chars and meta.get("targets", "kana") == model.vocab.kind and meta.get("lexicon") == model.vocab.lexicon
    own = model.state_dict()
    copied = {}
    skipped = []
    for key, value in state.items():
        if key not in own or own[key].shape != value.shape:
            continue
        if key not in trainable or (key.startswith("ctc_head.") and not same_vocab):
            skipped.append(key)
            continue
        copied[key] = value
    if not copied:
        raise ValueError(f"no trainable weights of {directory} fit this model")
    model.load_state_dict(copied, strict=False)
    return sorted(copied), sorted(skipped), len(state) - len(copied) - len(skipped)


def optimizer_groups(model, ctc_lr, lr):
    head = model.head_parameters()
    head_ids = {id(param) for param in head}
    rest = [param for param in model.parameters() if param.requires_grad and id(param) not in head_ids]
    groups = [{"params": head, "lr": ctc_lr}]
    if rest:
        groups.append({"params": rest, "lr": lr})
    return groups


def select(records, ids=None, limit=None):
    if ids:
        wanted = set(ids)
        records = [record for record in records if record["id"].rpartition(":")[0] in wanted or record["id"] in wanted]
    return records[:limit] if limit else records


def main(argv=None):
    utf8_console()
    parser = argparse.ArgumentParser()
    parser.add_argument("--shards", nargs="+", help="one or more shard directories; with --smoke the rows are used with synthetic audio")
    parser.add_argument("--repeat", nargs="+", type=int, help="times each --shards directory's rows are sampled per epoch, one positive integer per directory (default 1)")
    parser.add_argument("--targets", choices=TARGETS, default="kana", help="kana: hiragana from the rows' kana field; phone: the shared phone inventory from text and language")
    parser.add_argument("--lexicon", choices=LEXICONS, help="English pronunciations for --targets phone: cmudict (default) or kana (katakana readings only)")
    parser.add_argument("--init", help="start a new run from this checkpoint's weights that are trainable here and match in shape; its ctc_head is only taken when chars, targets and lexicon are identical; refused with --resume once --out holds a checkpoint")
    parser.add_argument("--out", required=True)
    parser.add_argument("--manifest", default=str(corpus.MANIFEST))
    parser.add_argument("--stage")
    parser.add_argument("--base", default=BASE)
    parser.add_argument("--language", default="ja")
    parser.add_argument("--split", default="train")
    parser.add_argument("--lambda-ctc", type=float, default=1.0)
    parser.add_argument("--p-drop", type=float, default=0.3)
    parser.add_argument("--max-steps", type=int, default=1000)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--lr", type=float, default=1e-5)
    parser.add_argument("--ctc-lr", type=float, default=1e-3)
    parser.add_argument("--warmup", type=int, default=50)
    parser.add_argument("--save-every", type=int, default=500)
    parser.add_argument("--log-every", type=int, default=10)
    parser.add_argument("--workers", type=int)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--device")
    parser.add_argument("--freeze-encoder", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--head", choices=("linear", "deep"), default="linear")
    parser.add_argument("--head-width", type=int, default=512)
    parser.add_argument("--head-depth", type=int, default=2)
    parser.add_argument("--unfreeze-top", type=int, default=0)
    parser.add_argument("--decoder", choices=("train", "freeze", "cross"), default="train")
    parser.add_argument("--cross-layers", type=int, default=0)
    parser.add_argument("--timestamps", action="store_true")
    parser.add_argument("--limit", type=int)
    parser.add_argument("--ids", nargs="*")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args(argv)
    if not args.smoke and not args.shards:
        parser.error("--shards is required")
    if args.decoder == "freeze" and not args.lambda_ctc:
        parser.error("--decoder freeze with --lambda-ctc 0 leaves nothing to train")
    if args.cross_layers < 0 or (args.cross_layers and args.decoder != "cross"):
        parser.error("--cross-layers needs --decoder cross and a positive count")
    if args.timestamps and args.lambda_ctc:
        parser.error("--timestamps needs --lambda-ctc 0")
    if args.repeat is not None and (not args.shards or len(args.repeat) != len(args.shards) or min(args.repeat) < 1):
        parser.error("--repeat needs one positive integer per --shards directory")
    if args.lexicon and args.targets != "phone":
        parser.error("--lexicon needs --targets phone")
    lexicon = (args.lexicon or "cmudict") if args.targets == "phone" else None
    if args.init and args.resume and (Path(args.out) / JOINT).is_file():
        parser.error(f"--init starts a new run but {args.out} already holds a checkpoint: drop --init to resume it, or pick another --out")

    device = pick_device(args.device or ("cpu" if args.smoke else None))
    if device.type == "cuda" and gpu_lock_foreign():
        print("gpu lock held by another process, skipped")
        return 0
    if lexicon is not None:
        from vocalrc import phones

        try:
            phones.load_lexicon(lexicon)
        except RuntimeError as error:
            print(error, file=sys.stderr)
            return 1
    torch.manual_seed(args.seed)
    out = Path(args.out)
    sources = {"shards": [str(Path(directory).resolve()) for directory in args.shards or []], "repeat": list(args.repeat or [1] * len(args.shards or []))}
    stage = args.stage or ("train_joint_smoke" if args.smoke else "train_joint")

    weights = {}
    if args.shards:
        try:
            everything, weights = read_sources(args.shards, args.repeat or [1] * len(args.shards))
        except ValueError as error:
            print(error, file=sys.stderr)
            return 1
    else:
        everything = smoke_records(True) if args.targets == "phone" else smoke_records()
    if args.smoke:
        manifest = smoke_manifest()
    else:
        manifest = corpus.load(args.manifest)
    context = segment_context(everything, manifest)
    records = select([record for record in everything if record.get("split") == args.split], args.ids, args.limit)
    if args.timestamps and not all(record.get("parts") for record in records):
        print("--timestamps needs windows whose records have timed parts", file=sys.stderr)
        return 1
    if not args.timestamps and any(record.get("tail") is not None for record in records):
        print("windows whose records have timed parts need --timestamps", file=sys.stderr)
        return 1

    resumed = args.resume and (out / JOINT).is_file()
    if resumed:
        model = JointModel.load(out, freeze_encoder=args.freeze_encoder)
        if model.vocab.kind != args.targets or model.vocab.lexicon != lexicon:
            print(f"{out} was trained with {model.vocab.kind} targets and lexicon {model.vocab.lexicon}", file=sys.stderr)
            return 1
    else:
        vocab = Vocab.phones(lexicon) if args.targets == "phone" else Vocab.build(record["kana"] for record in records)
        model = JointModel.create(vocab, base=None if args.smoke else args.base, config=tiny_config() if args.smoke else None, freeze_encoder=args.freeze_encoder, language=args.language, head=args.head, head_width=args.head_width, head_depth=args.head_depth, unfreeze_top=args.unfreeze_top)

    mode = f"cross:{args.cross_layers}" if args.decoder == "cross" and args.cross_layers else args.decoder
    if model.decoder_mode not in (None, mode):
        print(f"{out} was trained with decoder mode {model.decoder_mode}", file=sys.stderr)
        return 1
    model.decoder_mode = mode
    if args.lambda_ctc:
        model.ctc_trained = True
    elif not resumed:
        model.ctc_trained = False
    if args.decoder == "freeze":
        model.freeze_decoder()
    elif args.decoder == "cross":
        model.freeze_decoder(cross_attention(model.whisper.config.decoder_layers, args.cross_layers))
    if args.init and not resumed:
        try:
            copied, skipped, unmatched = init_from(model, args.init)
        except ValueError as error:
            print(error, file=sys.stderr)
            return 1
        print(f"init from {args.init}: {len(copied)} tensors copied, {len(skipped)} skipped with a matching shape, {unmatched} without a match")
        if skipped:
            print("skipped: " + ", ".join(skipped))

    kwargs = {"reader": smoke_reader} if args.smoke else {}
    dataset = JointDataset(records, model, context, args.p_drop, args.seed, timed=args.timestamps, **kwargs)
    if not len(dataset):
        print("no usable segments")
        return 1

    model.to(device).train()
    groups = optimizer_groups(model, args.ctc_lr, args.lr)
    optimizer = torch.optim.AdamW(groups, weight_decay=0.01)
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lambda s: min(1.0, (s + 1) / max(1, args.warmup)))
    step = 0
    state_path = out / STATE
    if args.resume and state_path.is_file():
        state = torch.load(state_path, map_location="cpu", weights_only=True)
        if "sources" in state and state["sources"] != sources:
            print(f"{out} was trained on {state['sources']}, not {sources}", file=sys.stderr)
            return 1
        optimizer.load_state_dict(state["optimizer"])
        scheduler.load_state_dict(state["scheduler"])
        step = state["step"]
        if "rng" in state:
            torch.set_rng_state(state["rng"])
        print(f"resumed from step {step}")

    workers = args.workers if args.workers is not None else (0 if args.smoke else 2)
    collate = partial(joint_collate, pad_id=model.pad_id)
    failed = dataset.dropped
    trained = 0
    repeats = [weights.get(record["id"], 1) for record in dataset.records] if args.repeat else None
    per_epoch = len(epoch_batches(len(dataset), args.batch_size, args.seed, 0, repeats))
    recent = []
    started = time.time()
    last_saved = step
    while step < args.max_steps:
        epoch, offset = divmod(step, per_epoch)
        dataset.set_epoch(epoch)
        batches = epoch_batches(len(dataset), args.batch_size, args.seed, epoch, repeats)[offset:]
        loader = DataLoader(dataset, batch_sampler=batches, collate_fn=collate, num_workers=workers)
        for batch in loader:
            failed += batch["failed"]
            step += 1
            if "features" in batch:
                with autocast(device):
                    result = model(
                        batch["features"].to(device),
                        decoder_input_ids=None if args.decoder == "freeze" else batch["decoder_input_ids"].to(device),
                        labels=None if args.decoder == "freeze" else batch["labels"].to(device),
                        kana=batch["kana"].to(device) if args.lambda_ctc else None,
                        kana_lengths=batch["kana_lengths"].to(device),
                        frames=batch["frames"].to(device),
                        lambda_ctc=args.lambda_ctc,
                    )
                loss = result["loss"]
                if math.isfinite(loss.item()):
                    optimizer.zero_grad(set_to_none=True)
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_([p for g in groups for p in g["params"]], 1.0)
                    optimizer.step()
                    scheduler.step()
                    trained += len(batch["ids"])
                    recent.append((loss.item(), result["ce"].item() if result["ce"] is not None else 0.0, result["ctc"].item() if result["ctc"] is not None else 0.0))
                else:
                    failed += len(batch["ids"])
            if recent and (step % args.log_every == 0 or step == args.max_steps):
                peak = torch.cuda.max_memory_allocated() / 2**30 if device.type == "cuda" else 0.0
                print(f"step {step}/{args.max_steps} loss {recent[-1][0]:.4f} ce {recent[-1][1]:.4f} ctc {recent[-1][2]:.4f} {time.time() - started:.0f}s peak {peak:.1f}GiB")
            if args.save_every and step % args.save_every == 0:
                save_checkpoint(model, optimizer, scheduler, step, out, sources)
                last_saved = step
            if step >= args.max_steps:
                break
    if last_saved != step or not (out / JOINT).is_file():
        save_checkpoint(model, optimizer, scheduler, step, out, sources)

    total = trained + failed
    if not args.dry_run:
        corpus.write_report(
            stage,
            {
                "counts": corpus.counts({} if args.smoke else manifest),
                "processed": trained,
                "failed": failed,
                "yield": trained / total if total else None,
                "steps": step,
                "last_loss": recent[-1][0] if recent else None,
                "last_ce": recent[-1][1] if recent else None,
                "last_ctc": recent[-1][2] if recent else None,
                "segments": len(dataset),
                "out": str(out),
                "args": vars(args),
            },
        )
    print(f"{step} steps, {trained} segments trained, {failed} failed, saved {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
