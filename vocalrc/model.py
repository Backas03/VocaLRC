import json
import math
import os
import re
import unicodedata
from pathlib import Path

import torch
import torch.nn.functional as F
from torch import nn

from vocalrc import songs

if (songs.ROOT / "pyproject.toml").is_file():
    os.environ.setdefault("HF_HOME", str(songs.MODELS))
os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")

BASE = "openai/whisper-large-v3-turbo"
SAMPLE_RATE = 16000
WINDOW_SECONDS = 30
WINDOW_FRAMES = 1500
FRAME_SECONDS = WINDOW_SECONDS / WINDOW_FRAMES
WINDOW_SAMPLES = WINDOW_SECONDS * SAMPLE_RATE
MAX_LABELS = 448
GPU_LOCK = songs.RESULTS / "jobs" / "gpu.lock"
WEIGHTS = "weights.pt"
META = "meta.json"
HEAD_LAYERS = (8, 12, 16, 20, 24, 28, 32)
TARGETS = ("kana", "phone")
LEXICONS = ("cmudict", "kana")


def normalize_kana(text):
    out = []
    for ch in unicodedata.normalize("NFKC", text):
        code = ord(ch)
        if 0x30A1 <= code <= 0x30F6:
            ch = chr(code - 0x60)
        if 0x3041 <= ord(ch) <= 0x3096 or ch == "ー":
            out.append(ch)
    return "".join(out)


class Vocab:
    def __init__(self, chars, kind="kana", lexicon=None):
        if kind not in TARGETS:
            raise ValueError(f"unknown target kind {kind!r}")
        if kind == "kana" and lexicon is not None:
            raise ValueError("kana targets take no lexicon")
        if kind == "phone" and lexicon not in LEXICONS:
            raise ValueError(f"phone targets need a lexicon from {LEXICONS}, got {lexicon!r}")
        self.chars = list(chars)
        self.kind = kind
        self.lexicon = lexicon
        self.index = {ch: i + 1 for i, ch in enumerate(self.chars)}

    @classmethod
    def build(cls, texts, kind="kana", lexicon=None):
        if kind == "phone":
            return cls(sorted({ch for text in texts for ch in text}), kind, lexicon)
        return cls(sorted({ch for text in texts for ch in normalize_kana(text)}), kind)

    @classmethod
    def phones(cls, lexicon):
        from vocalrc import phones

        return cls(phones.inventory(), "phone", lexicon)

    @classmethod
    def from_meta(cls, meta):
        return cls(meta["chars"], meta.get("targets", "kana"), meta.get("lexicon"))

    def describe(self, meta):
        meta["targets"] = self.kind
        if self.lexicon is not None:
            meta["lexicon"] = self.lexicon
        return meta

    @property
    def size(self):
        return len(self.chars) + 1

    def encode(self, text):
        if self.kind == "phone":
            return [self.index[ch] for ch in text if ch in self.index]
        return [self.index[ch] for ch in normalize_kana(text) if ch in self.index]


def frames_for(seconds):
    return min(WINDOW_FRAMES, max(1, math.ceil(seconds / FRAME_SECONDS - 1e-9)))


def frame_seconds(frame):
    return frame * FRAME_SECONDS


def pid_alive(pid):
    if os.name == "nt":
        import ctypes

        kernel = ctypes.WinDLL("kernel32", use_last_error=True)
        kernel.OpenProcess.restype = ctypes.c_void_p
        handle = kernel.OpenProcess(0x1000, False, pid)
        if not handle:
            return ctypes.get_last_error() == 5
        try:
            code = ctypes.c_ulong()
            return bool(kernel.GetExitCodeProcess(ctypes.c_void_p(handle), ctypes.byref(code))) and code.value == 259
        finally:
            kernel.CloseHandle(ctypes.c_void_p(handle))
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    return True


def gpu_lock_foreign(path=GPU_LOCK):
    path = Path(path)
    if not path.is_file():
        return False
    try:
        text = path.read_text(encoding="utf-8", errors="replace")
    except OSError:
        return True
    try:
        pid = int(json.loads(text)["pid"])
    except (ValueError, KeyError, TypeError):
        found = re.search(r"\d+", text)
        pid = int(found.group()) if found else None
    mine = {os.getpid(), os.getppid()}
    if os.environ.get("VOCALRC_GPU_LOCK_PID", "").isdigit():
        mine.add(int(os.environ["VOCALRC_GPU_LOCK_PID"]))
    return pid is not None and pid not in mine and pid_alive(pid)


def pick_device(name=None):
    return torch.device(name or ("cuda" if torch.cuda.is_available() else "cpu"))


def autocast(device, dtype=None):
    return torch.autocast(device_type=device.type, dtype=dtype or torch.bfloat16, enabled=device.type == "cuda")


def tiny_config(vocab_size=200, mel=16):
    from transformers import WhisperConfig

    return WhisperConfig(
        vocab_size=vocab_size,
        num_mel_bins=mel,
        d_model=32,
        encoder_layers=2,
        decoder_layers=2,
        encoder_attention_heads=2,
        decoder_attention_heads=2,
        encoder_ffn_dim=64,
        decoder_ffn_dim=64,
        max_target_positions=64,
        pad_token_id=0,
        bos_token_id=1,
        eos_token_id=2,
        decoder_start_token_id=3,
        suppress_tokens=None,
        begin_suppress_tokens=None,
    )


class Extractor:
    def __init__(self, base=None, mel=128):
        from transformers import WhisperFeatureExtractor

        if base:
            self.extractor = WhisperFeatureExtractor.from_pretrained(base)
        else:
            self.extractor = WhisperFeatureExtractor(feature_size=mel)

    def __call__(self, audio):
        return self.extractor(audio, sampling_rate=SAMPLE_RATE, return_tensors="np").input_features[0]

    def whole(self, audio):
        out = self.extractor(audio, sampling_rate=SAMPLE_RATE, return_tensors="np", truncation=False, padding="longest", return_attention_mask=True)
        return out.input_features[0], out.attention_mask[0]


class CtcBody(nn.Module):
    def __init__(self, d_model, layers=HEAD_LAYERS, width=512, depth=2, heads=8, dropout=0.1):
        super().__init__()
        self.layers = tuple(layers)
        self.mix = nn.Parameter(torch.zeros(len(self.layers)))
        self.norm = nn.LayerNorm(d_model)
        self.proj = nn.Linear(d_model, width)
        self.conv = nn.Conv1d(width, width, 5, padding=2)
        block = nn.TransformerEncoderLayer(width, heads, width * 2, dropout, activation="gelu", batch_first=True, norm_first=True)
        self.blocks = nn.TransformerEncoder(block, depth, enable_nested_tensor=False)
        self.out_norm = nn.LayerNorm(width)

    def forward(self, states):
        last = len(states) - 1
        chosen = torch.stack([states[min(index, last)] for index in self.layers])
        weights = torch.softmax(self.mix, 0).to(chosen.dtype)
        mixed = (weights[:, None, None, None] * chosen).sum(0)
        x = self.proj(self.norm(mixed))
        x = x + F.gelu(self.conv(x.transpose(1, 2))).transpose(1, 2)
        return self.out_norm(self.blocks(x))


def head_options(meta):
    return {
        "head": meta.get("head", "linear"),
        "head_width": meta.get("head_width", 512),
        "head_depth": meta.get("head_depth", 2),
        "unfreeze_top": meta.get("unfreeze_top", 0),
    }


class VocaLRC(nn.Module):
    def __init__(self, whisper, vocab, base=None, freeze_encoder=True, ctc_only=False, head="linear", head_width=512, head_depth=2, unfreeze_top=0):
        super().__init__()
        self.whisper = whisper
        self.vocab = vocab
        self.base = base
        self.head_kind = head
        self.head_width = head_width
        self.head_depth = head_depth
        self.unfreeze_top = unfreeze_top
        if head == "deep":
            self.ctc_body = CtcBody(whisper.config.d_model, width=head_width, depth=head_depth)
            self.ctc_head = nn.Linear(head_width, vocab.size)
        else:
            self.ctc_body = None
            self.ctc_head = nn.Linear(whisper.config.d_model, vocab.size)
        self.configure(freeze_encoder, ctc_only)

    @classmethod
    def create(cls, vocab, base=BASE, config=None, freeze_encoder=True, ctc_only=False, **head):
        from transformers import WhisperForConditionalGeneration

        if config is not None:
            return cls(WhisperForConditionalGeneration(config), vocab, None, freeze_encoder, ctc_only, **head)
        whisper = WhisperForConditionalGeneration.from_pretrained(base, dtype=torch.float32)
        return cls(whisper, vocab, base, freeze_encoder, ctc_only, **head)

    def head_parameters(self):
        params = list(self.ctc_head.parameters())
        if self.ctc_body is not None:
            params += list(self.ctc_body.parameters())
        return params

    def configure(self, freeze_encoder, ctc_only):
        self.freeze_encoder = (freeze_encoder or ctc_only) and self.unfreeze_top == 0
        self.ctc_only = ctc_only
        encoder = self.whisper.model.encoder
        for param in self.whisper.parameters():
            param.requires_grad = False
        if not ctc_only:
            for param in self.whisper.model.decoder.parameters():
                param.requires_grad = True
        if self.unfreeze_top > 0:
            for layer in encoder.layers[-self.unfreeze_top :]:
                for param in layer.parameters():
                    param.requires_grad = True
            for param in encoder.layer_norm.parameters():
                param.requires_grad = True
        elif not self.freeze_encoder and not ctc_only:
            for param in encoder.parameters():
                param.requires_grad = True
        for param in self.head_parameters():
            param.requires_grad = True
        self.train(self.training)

    def train(self, mode=True):
        super().train(mode)
        if self.freeze_encoder:
            self.whisper.model.encoder.eval()
        return self

    def extractor(self):
        return Extractor(self.base, self.whisper.config.num_mel_bins)

    def encode_states(self, features, wanted=False):
        encoder = self.whisper.model.encoder
        wanted = wanted or self.ctc_body is not None
        if self.freeze_encoder:
            with torch.no_grad():
                out = encoder(features, output_hidden_states=wanted)
        else:
            out = encoder(features, output_hidden_states=wanted)
        return out.last_hidden_state, out.hidden_states

    def encode(self, features):
        return self.encode_states(features)[0]

    def head_logits(self, hidden, states):
        return self.ctc_head(hidden if self.ctc_body is None else self.ctc_body(states))

    def log_probs(self, features, hear=None):
        hidden, states = self.encode_states(features, hear is not None)
        if hear is not None:
            hear(states)
        return self.head_logits(hidden, states).float().log_softmax(-1)

    def forward(self, features, labels=None, kana=None, kana_lengths=None, frames=None, lambda_ctc=1.0):
        from transformers.modeling_outputs import BaseModelOutput

        hidden, states = self.encode_states(features)
        total = None
        ce = None
        ctc = None
        if labels is not None and not self.ctc_only:
            ce = self.whisper(encoder_outputs=BaseModelOutput(last_hidden_state=hidden), labels=labels).loss.float()
            total = ce
        if kana is not None:
            log_probs = self.head_logits(hidden, states).float().log_softmax(-1).transpose(0, 1)
            ctc = F.ctc_loss(log_probs, kana, frames, kana_lengths, blank=0, zero_infinity=True)
            total = lambda_ctc * ctc if total is None else total + lambda_ctc * ctc
        return {"loss": total, "ce": ce, "ctc": ctc}

    def trainable_state(self):
        names = {name for name, param in self.named_parameters() if param.requires_grad}
        return {key: value.detach().cpu() for key, value in self.state_dict().items() if key in names}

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
            "ctc_only": self.ctc_only,
            "head": self.head_kind,
            "head_width": self.head_width,
            "head_depth": self.head_depth,
            "unfreeze_top": self.unfreeze_top,
        }
        temp = path / (META + ".tmp")
        temp.write_text(json.dumps(self.vocab.describe(meta), ensure_ascii=False), encoding="utf-8")
        os.replace(temp, path / META)

    @classmethod
    def load(cls, path, device="cpu", freeze_encoder=None, ctc_only=None):
        from transformers import WhisperConfig

        path = Path(path)
        meta = json.loads((path / META).read_text(encoding="utf-8"))
        config = WhisperConfig.from_dict(meta["config"]) if meta["base"] is None else None
        model = cls.create(
            Vocab.from_meta(meta),
            base=meta["base"],
            config=config,
            freeze_encoder=meta["freeze_encoder"] if freeze_encoder is None else freeze_encoder,
            ctc_only=meta["ctc_only"] if ctc_only is None else ctc_only,
            **head_options(meta),
        )
        state = torch.load(path / WEIGHTS, map_location="cpu", weights_only=True)
        result = model.load_state_dict(state, strict=False)
        if result.unexpected_keys:
            raise ValueError("unexpected checkpoint keys: " + ", ".join(result.unexpected_keys))
        return model.to(device)
