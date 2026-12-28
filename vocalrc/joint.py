import json
import os
import random
from pathlib import Path

import numpy as np
import soundfile
import torch
from torch.utils.data import Dataset

from vocalrc.dataset import SegmentDataset, collate, pad, read_segment
from vocalrc.model import BASE, SAMPLE_RATE, WEIGHTS, WINDOW_SAMPLES, VocaLRC, Vocab, autocast, head_options

JOINT = "joint.json"


LOOP_REPEATS = 4
LOOP_UNIT = 12
DECODES = ("greedy", "window", "long")
BEAMS = 5
TEMPERATURES = (0.0, 0.2, 0.4, 0.6, 0.8, 1.0)
COMPRESSION_RATIO = 1.35
LOGPROB = -1.0
NO_SPEECH = 0.6
STAMP = 0.02
INITIAL = 1.0


def trim_loop(tokens, repeats=LOOP_REPEATS, unit=LOOP_UNIT):
    for size in range(1, unit + 1):
        need = size * repeats
        if len(tokens) < need:
            continue
        tail = tokens[-need:]
        if all(tail[i] == tail[i % size] for i in range(need)):
            end = len(tokens) - need + size
            return tokens[:end], True
    return tokens, False


def build_prompt(title=None, artist=None, previous=None):
    header = " - ".join(part.strip() for part in (title, artist) if part and part.strip())
    return "\n".join(part for part in (header, (previous or "").strip()) if part)


class WhisperTokens:
    kind = "whisper"

    def __init__(self, base, language):
        from transformers import WhisperTokenizer

        self.tokenizer = WhisperTokenizer.from_pretrained(base, language=language, task="transcribe", predict_timestamps=False)
        ids = self.tokenizer.convert_tokens_to_ids
        self.sot = ids("<|startoftranscript|>")
        self.prev = ids("<|startofprev|>")
        self.eot = ids("<|endoftext|>")
        self.task = [ids(f"<|{language}|>"), ids("<|transcribe|>"), ids("<|notimestamps|>")]
        self.time = ids("<|0.00|>")
        self.last = ids("<|30.00|>")

    def stamp(self, seconds):
        return min(self.last, self.time + max(0, round(seconds / STAMP)))

    def text(self, text):
        return self.tokenizer(text, add_special_tokens=False).input_ids

    def prompt(self, text):
        return self.text(" " + text.strip())

    def decode(self, ids):
        return self.tokenizer.decode(ids, skip_special_tokens=True).strip()

    def suppress(self, vocab_size):
        return list(range(self.eot + 1, vocab_size))


class SmokeTokens:
    kind = "smoke"
    sot = 3
    prev = 4
    eot = 2
    task = [5, 6, 7]
    time = 160

    def __init__(self):
        self.chars = {}

    def stamp(self, seconds):
        return self.time + min(30, max(0, round(seconds)))

    def text(self, text):
        ids = []
        for ch in text:
            token = 10 + ord(ch) % 150
            self.chars.setdefault(token, ch)
            ids.append(token)
        return ids

    def prompt(self, text):
        return self.text(text.strip())

    def decode(self, ids):
        return "".join(self.chars.get(token, "") for token in ids if token >= 10)

    def suppress(self, vocab_size):
        return [token for token in range(vocab_size) if token != self.eot and token < 10]


def make_tokens(kind, base, language):
    return SmokeTokens() if kind == "smoke" else WhisperTokens(base, language)


def prefix_ids(tokens, max_positions, title=None, artist=None, previous=None, timed=False):
    prompt = build_prompt(title, artist, previous)
    head = []
    if prompt:
        body = tokens.prompt(prompt)[-(max_positions // 2 - 1) :]
        if body:
            head = [tokens.prev] + body
    return head + [tokens.sot] + (tokens.task[:-1] if timed else tokens.task)


def shifted(prefix, target):
    full = prefix + target
    labels = list(full[1:])
    for i in range(len(prefix) - 1):
        labels[i] = -100
    return full[:-1], labels


def encode_example(tokens, max_positions, text, title=None, artist=None, previous=None):
    prefix = prefix_ids(tokens, max_positions, title, artist, previous)
    return shifted(prefix, tokens.text(text)[: max(0, max_positions - len(prefix))] + [tokens.eot])


def encode_timed(tokens, max_positions, parts, tail=None, title=None, artist=None, previous=None):
    prefix = prefix_ids(tokens, max_positions, title, artist, previous, True)
    room = max_positions - len(prefix) - 1
    target = []
    for start, end, text in parts:
        piece = [tokens.stamp(start if target else min(start, INITIAL))] + tokens.text(text) + [tokens.stamp(end)]
        if len(target) + len(piece) > room:
            tail = start
            break
        target += piece
    if not target:
        return None
    if tail is not None:
        target.append(tokens.stamp(tail))
    return shifted(prefix, target + [tokens.eot])


def segment_context(records, manifest=None):
    manifest = manifest or {}
    texts = {record["id"]: record.get("text", "") for record in records}
    out = {}
    for record in records:
        song, _, index = record["id"].rpartition(":")
        meta = manifest.get(song) or {}
        previous = record.get("previous")
        if previous is None and song and index.isdigit():
            previous = texts.get(f"{song}:{int(index) - 1}", "")
        out[record["id"]] = {"title": meta.get("title") or "", "artist": meta.get("artist") or "", "previous": previous or ""}
    return out


class JointDataset(Dataset):
    def __init__(self, records, model, context=None, p_drop=0.0, seed=0, reader=read_segment, timed=False):
        self.segments = SegmentDataset(records, model.vocab, model.extractor(), None, reader)
        self.timed = timed
        self.tokens = model.tokens
        self.max_positions = model.whisper.config.max_target_positions
        self.context = context or {}
        self.p_drop = p_drop
        self.seed = seed
        self.epoch = 0

    @property
    def records(self):
        return self.segments.records

    @property
    def dropped(self):
        return self.segments.dropped

    def set_epoch(self, epoch):
        self.epoch = epoch

    def fields(self, record):
        found = self.context.get(record["id"], {})
        rng = random.Random(f"{self.seed}:{self.epoch}:{record['id']}")
        return {key: ("" if rng.random() < self.p_drop else found.get(key, "")) for key in ("title", "artist", "previous")}

    def __len__(self):
        return len(self.segments)

    def __getitem__(self, index):
        item = self.segments[index]
        if item is None:
            return None
        record = self.segments.records[index]
        if self.timed:
            encoded = encode_timed(self.tokens, self.max_positions, record["parts"], record.get("tail"), **self.fields(record))
            if encoded is None:
                return None
        else:
            encoded = encode_example(self.tokens, self.max_positions, record["text"], **self.fields(record))
        inputs, labels = encoded
        item["decoder_input_ids"] = torch.tensor(inputs, dtype=torch.long)
        item["labels"] = torch.tensor(labels, dtype=torch.long)
        return item


def joint_collate(items, pad_id=0):
    batch = collate(items)
    kept = [item for item in items if item is not None]
    if kept:
        batch["decoder_input_ids"] = pad([item["decoder_input_ids"] for item in kept], pad_id)
    return batch


CROSS_ATTENTION = ("encoder_attn",)


def cross_attention(layers, top=0):
    if not top:
        return CROSS_ATTENTION
    return tuple(f"layers.{index}.encoder_attn" for index in range(max(0, layers - top), layers))


class JointModel(VocaLRC):
    def __init__(self, whisper, vocab, base=None, freeze_encoder=True, language="ja", tokens=None, **head):
        super().__init__(whisper, vocab, base, freeze_encoder, False, **head)
        self.language = language
        self.decoder_mode = None
        self.ctc_trained = True
        self.tokens = tokens or make_tokens("smoke" if base is None else "whisper", base, language)

    @classmethod
    def create(cls, vocab, base=BASE, config=None, freeze_encoder=True, language="ja", tokens=None, **head):
        from transformers import WhisperForConditionalGeneration

        if config is not None:
            return cls(WhisperForConditionalGeneration(config), vocab, None, freeze_encoder, language, tokens, **head)
        whisper = WhisperForConditionalGeneration.from_pretrained(base, dtype=torch.float32)
        return cls(whisper, vocab, base, freeze_encoder, language, tokens, **head)

    def freeze_decoder(self, keep=()):
        for name, param in self.whisper.model.decoder.named_parameters():
            param.requires_grad = any(part in name for part in keep)
        for param in self.whisper.proj_out.parameters():
            param.requires_grad = False

    @property
    def pad_id(self):
        return self.whisper.config.pad_token_id

    def sequence(self, text, title=None, artist=None, previous=None):
        return encode_example(self.tokens, self.whisper.config.max_target_positions, text, title, artist, previous)

    def forward(self, features, decoder_input_ids=None, labels=None, kana=None, kana_lengths=None, frames=None, lambda_ctc=1.0):
        import torch.nn.functional as F
        from transformers.modeling_outputs import BaseModelOutput

        hidden, states = self.encode_states(features)
        total = None
        ce = None
        ctc = None
        if labels is not None:
            output = self.whisper(encoder_outputs=BaseModelOutput(last_hidden_state=hidden), decoder_input_ids=decoder_input_ids, labels=labels)
            ce = output.loss.float()
            total = ce
        if kana is not None:
            log_probs = self.head_logits(hidden, states).float().log_softmax(-1).transpose(0, 1)
            ctc = F.ctc_loss(log_probs, kana, frames, kana_lengths, blank=0, zero_infinity=True)
            total = lambda_ctc * ctc if total is None else total + lambda_ctc * ctc
        return {"loss": total, "ce": ce, "ctc": ctc}

    @torch.no_grad()
    def decode(self, features, title=None, artist=None, previous=None, max_new=None):
        from transformers.modeling_outputs import BaseModelOutput

        device = features.device
        limit = self.whisper.config.max_target_positions
        prefix = prefix_ids(self.tokens, limit, title, artist, previous)
        hidden = BaseModelOutput(last_hidden_state=self.encode(features))
        suppress = torch.tensor(self.tokens.suppress(self.whisper.config.vocab_size), dtype=torch.long, device=device)
        inputs = torch.tensor([prefix], dtype=torch.long, device=device)
        past = None
        out = []
        budget = limit - len(prefix) if max_new is None else min(max_new, limit - len(prefix))
        for _ in range(max(0, budget)):
            result = self.whisper(encoder_outputs=hidden, decoder_input_ids=inputs, past_key_values=past, use_cache=True)
            past = result.past_key_values
            logits = result.logits[0, -1].float()
            if len(suppress):
                logits[suppress] = float("-inf")
            token = int(logits.argmax())
            if token == self.tokens.eot:
                break
            out.append(token)
            out, looped = trim_loop(out)
            if looped:
                break
            inputs = torch.tensor([[token]], dtype=torch.long, device=device)
        return self.tokens.decode(out)

    @torch.no_grad()
    def generate(self, features, mask=None, title=None, artist=None, previous=None, beams=BEAMS):
        options = {
            "language": self.language,
            "task": "transcribe",
            "num_beams": beams,
            "temperature": TEMPERATURES,
            "compression_ratio_threshold": COMPRESSION_RATIO,
            "logprob_threshold": LOGPROB,
            "return_timestamps": mask is not None,
        }
        if mask is not None:
            options.update(attention_mask=mask, no_speech_threshold=NO_SPEECH, condition_on_prev_tokens=False)
        head = prefix_ids(self.tokens, self.whisper.config.max_target_positions, title, artist, previous)
        head = head[: len(head) - 1 - len(self.tokens.task)]
        if head:
            options["prompt_ids"] = torch.tensor(head, dtype=torch.long, device=features.device)
        inner = self.whisper.generate_with_fallback

        def fallback(*args, **kwargs):
            kwargs["generation_config"].num_beams = beams
            return inner(*args, **kwargs)

        self.whisper.generate_with_fallback = fallback
        try:
            ids = self.whisper.generate(features, **options)
        finally:
            del self.whisper.generate_with_fallback
        return self.tokens.decode(ids[0].tolist())

    def transcribe(self, audio, title=None, artist=None, previous=None, decode="greedy", beams=BEAMS):
        if decode not in DECODES:
            raise ValueError(decode)
        if isinstance(audio, (str, os.PathLike)):
            audio, rate = soundfile.read(str(audio), dtype="float32", always_2d=True)
            if rate != SAMPLE_RATE:
                raise ValueError(f"{rate} Hz")
            audio = audio.mean(axis=1)
        audio = np.asarray(audio, dtype="float32")
        extract = self.extractor()
        device = next(self.parameters()).device
        was_training = self.training
        self.eval()
        segments = []
        try:
            if decode == "long" and len(audio) > WINDOW_SAMPLES:
                features, mask = (torch.from_numpy(np.ascontiguousarray(part))[None].to(device) for part in extract.whole(audio))
                with autocast(device):
                    text = self.generate(features, mask, title, artist, previous, beams)
                return {"text": text, "segments": [{"start": 0.0, "end": round(len(audio) / SAMPLE_RATE, 3), "text": text}]}
            for first in range(0, max(1, len(audio)), WINDOW_SAMPLES):
                window = audio[first : first + WINDOW_SAMPLES]
                features = torch.from_numpy(np.ascontiguousarray(extract(window)))[None].to(device)
                with autocast(device):
                    if decode == "greedy":
                        text = self.decode(features, title, artist, previous)
                    else:
                        text = self.generate(features, None, title, artist, previous, beams)
                start = first / SAMPLE_RATE
                segments.append({"start": round(start, 3), "end": round(start + len(window) / SAMPLE_RATE, 3), "text": text})
                if text:
                    previous = text
        finally:
            self.train(was_training)
        return {"text": "".join(segment["text"] for segment in segments), "segments": segments}

    def save(self, path):
        path = Path(path)
        path.mkdir(parents=True, exist_ok=True)
        temp = path / (WEIGHTS + ".tmp")
        torch.save(self.trainable_state() if self.base else self.state_dict(), temp)
        os.replace(temp, path / WEIGHTS)
        meta = {
            "base": self.base,
            "config": json.loads(self.whisper.config.to_json_string()),
            "chars": self.vocab.chars,
            "freeze_encoder": self.freeze_encoder,
            "language": self.language,
            "decoder": self.decoder_mode,
            "ctc": self.ctc_trained,
            "tokens": self.tokens.kind,
            "head": self.head_kind,
            "head_width": self.head_width,
            "head_depth": self.head_depth,
            "unfreeze_top": self.unfreeze_top,
        }
        temp = path / (JOINT + ".tmp")
        temp.write_text(json.dumps(self.vocab.describe(meta), ensure_ascii=False), encoding="utf-8")
        os.replace(temp, path / JOINT)

    @classmethod
    def load(cls, path, device="cpu", freeze_encoder=None):
        from transformers import WhisperConfig

        path = Path(path)
        meta = json.loads((path / JOINT).read_text(encoding="utf-8"))
        config = WhisperConfig.from_dict(meta["config"]) if meta["base"] is None else None
        model = cls.create(
            Vocab.from_meta(meta),
            base=meta["base"],
            config=config,
            freeze_encoder=meta["freeze_encoder"] if freeze_encoder is None else freeze_encoder,
            language=meta["language"],
            tokens=make_tokens(meta["tokens"], meta["base"], meta["language"]),
            **head_options(meta),
        )
        state = torch.load(path / WEIGHTS, map_location="cpu", weights_only=True)
        result = model.load_state_dict(state, strict=False)
        if result.unexpected_keys:
            raise ValueError("unexpected checkpoint keys: " + ", ".join(result.unexpected_keys))
        model.decoder_mode = meta.get("decoder")
        model.ctc_trained = meta.get("ctc", True)
        return model.to(device)
