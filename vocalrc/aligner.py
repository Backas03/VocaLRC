import json
import math
from functools import cache
from pathlib import Path

import numpy as np
import soundfile
import torch
import torchaudio.functional as audio_functional
from rapidfuzz.distance import Levenshtein

from vocalrc.model import FRAME_SECONDS, META, SAMPLE_RATE, WEIGHTS, WINDOW_SAMPLES, VocaLRC, Vocab, autocast, frames_for, head_options
from vocalrc.text import fold, kana_sources
from vocalrc.voice import Voice, VoiceHead

JOINT_META = "joint.json"
CALIBRATION = "calibration.json"
STRAY_SECONDS = 2.0
FAINT = 0.02
FAINT_SECONDS = 0.75
FAINT_SHARE = 0.5
WORD_TAIL = 0.2
LONGEST_LETTER = 4.0
LONGEST_PAUSE = 2.0
TIMINGS = ("lrc", "voice")
HEAD_KEYS = ("ctc_body.", "ctc_head.")
ENCODER_KEYS = "whisper.model.encoder."


def blank():
    return {"onset": None, "end": None, "confidence": 0.0}


def line_kana(text):
    from vocalrc import g2p

    try:
        return g2p.sung_kana(text)
    except ImportError:
        from vocalrc import hangul

        return "".join(hangul.kana(piece) if korean else kana_sources(fold(piece))[0] for piece, korean in hangul.pieces(text))


def line_target(text, kind="kana", language=None, lexicon=None):
    if kind == "phone":
        from vocalrc import phones

        return phones.phones(text, language or phones.infer([text]), phones.load_lexicon(lexicon))
    return line_kana(text)


def song_language(lines):
    from vocalrc import phones

    return phones.infer(lines)


def read_audio(path):
    audio, rate = soundfile.read(path, dtype="float32", always_2d=True)
    if rate != SAMPLE_RATE:
        raise ValueError(f"{path}: {rate} Hz")
    return audio.mean(axis=1)


def load_samples(audio):
    if isinstance(audio, (str, Path)):
        return read_audio(audio)
    return np.asarray(audio, dtype="float32").reshape(-1)


def audio_seconds(audio):
    if isinstance(audio, (str, Path)):
        return soundfile.info(str(audio)).duration
    return np.asarray(audio).reshape(-1).shape[0] / SAMPLE_RATE


@torch.no_grad()
def song_log_probs(model, samples, extract, device, batch_size=4, dtype=None, hear=None):
    windows = [samples[start : start + WINDOW_SAMPLES] for start in range(0, max(1, len(samples)), WINDOW_SAMPLES)]
    parts = []
    for first in range(0, len(windows), batch_size):
        chunk = windows[first : first + batch_size]
        features = torch.from_numpy(np.stack([extract(window) for window in chunk])).to(device)
        with autocast(device, dtype):
            log_probs = model.log_probs(features, hear).float().cpu()
        for window, scores in zip(chunk, log_probs):
            parts.append(scores[: frames_for(len(window) / SAMPLE_RATE)])
    return torch.cat(parts)


def read_lag(path):
    path = Path(path) / CALIBRATION
    if not path.is_file():
        return 0.0
    return float(json.loads(path.read_text(encoding="utf-8")).get("onset_lag", 0.0))


def read_voice_lead(path):
    path = Path(path) / CALIBRATION
    if not path.is_file():
        return None
    lead = json.loads(path.read_text(encoding="utf-8")).get("voice_lead")
    return None if lead is None else float(lead)


def timed_lag(model, timing):
    if timing not in TIMINGS:
        raise ValueError(f"timing must be one of {', '.join(TIMINGS)}, not {timing}")
    lag = getattr(model, "onset_lag", 0.0)
    if timing == "lrc":
        return lag
    lead = getattr(model, "voice_lead", None)
    if lead is None:
        raise ValueError("this model has no voice_lead in its calibration, so it can only give lrc timing")
    return lag - lead


def typical_step(grouped):
    steps = sorted(after.start - before.start for members in grouped.values() for before, after in zip(members, members[1:]))
    return steps[len(steps) // 2] if steps else 0


def head_frame(members, step, reach=STRAY_SECONDS):
    limit = reach / FRAME_SECONDS
    lead = 0
    while lead < len(members) - 1 and members[lead + 1].start - members[lead].start > limit:
        lead += 1
    faint = 0
    while faint < len(members) and members[faint].score < FAINT:
        faint += 1
    if lead < faint <= min(int(FAINT_SHARE * len(members)), len(members) - 1):
        if members[faint].start - members[0].start > faint * step + FAINT_SECONDS / FRAME_SECONDS:
            lead = faint
    return max(members[0].start, members[lead].start - lead * step)


def spread(onsets, end):
    out = []
    while len(out) < len(onsets):
        onset = onsets[len(out)]
        count = onsets.count(onset)
        stop = onsets[len(out) + count] if len(out) + count < len(onsets) else max(end, onset)
        out += [onset + (stop - onset) * place / count for place in range(count)]
    return out


def last_sound(sounds, voice):
    if voice is not None:
        for (_, end), (following, _) in zip(sounds, sounds[1:]):
            if voice.rest(end, following) > LONGEST_PAUSE:
                return end
    return sounds[-1][1]


def letter_times(members, owner, onset, start, lag, voice=None):
    grouped = {}
    for span, letter in zip(members, owner):
        grouped.setdefault(letter, []).append((start + span.start * FRAME_SECONDS - lag, start + span.end * FRAME_SECONDS - lag))
    groups = list(grouped.values())
    heard = [sounds[0][0] for sounds in groups]
    ends = [last_sound([sound for sound in sounds if sound[1] > onset] or sounds, voice) + WORD_TAIL for sounds in groups]
    onsets = spread([onset] + [max(onset, time) for time in heard[1:]], ends[-1])
    times = []
    for index, first in enumerate(onsets):
        end = ends[index] if voice is None else voice.held(max(first, ends[index]))
        following = onsets[index + 1] if index + 1 < len(onsets) else max(first, end)
        times.append((first, min(end, following) if end > first else following))
    return times


def word_times(words, times, limit, voice=None):
    out = []
    rest = iter(times)
    for texts in words:
        own = [next(rest) for _ in texts]
        if voice is not None:
            later = range((len(own) + 1) // 2, len(own))
            kept = next((index for index in later if voice.rest(own[index - 1][1], own[index][0]) > LONGEST_PAUSE), len(own))
            texts = texts[: kept - 1] + ["".join(texts[kept - 1 :])]
            own = own[:kept]
        ends = [onset for onset, _ in own[1:]] + [own[-1][1]]
        letters = []
        for text, (onset, _), end in zip(texts, own, ends):
            onset = min(onset, limit)
            letters.append({"text": text, "onset": round(onset, 3), "end": round(min(end, onset + LONGEST_LETTER, limit), 3)})
        out.append({"text": "".join(texts), "onset": letters[0]["onset"], "end": letters[-1]["end"], "letters": letters})
    return out


def line_spans(log_probs, targets, start=0.0, lag=0.0, parts=None, voice=None):
    results = [blank() for _ in targets]
    flat = [token for target in targets for token in target]
    owner = [index for index, target in enumerate(targets) for _ in target]
    if not flat:
        return results
    broken = torch.isnan(log_probs).any(-1) | torch.isposinf(log_probs).any(-1)
    if broken.any():
        log_probs = log_probs.clone()
        log_probs[broken] = -math.log(log_probs.shape[-1])
    try:
        alignment, scores = audio_functional.forced_align(log_probs[None], torch.tensor([flat], dtype=torch.int32), blank=0)
    except (RuntimeError, IndexError):
        return results
    spans = audio_functional.merge_tokens(alignment[0], scores[0].exp())
    if len(spans) != len(flat):
        return results
    grouped = {}
    for span, index in zip(spans, owner):
        grouped.setdefault(index, []).append(span)
    step = typical_step(grouped)
    for index, members in grouped.items():
        confidence = sum(float(span.score) for span in members) / len(members)
        if not math.isfinite(confidence):
            confidence = 0.0
        onset = max(start, start + head_frame(members, step) * FRAME_SECONDS - lag)
        results[index] = {
            "onset": round(onset, 3),
            "end": round(max(onset, start + members[-1].end * FRAME_SECONDS), 3),
            "confidence": round(min(max(confidence, 0.0), 1.0), 4),
        }
    if parts is not None:
        limit = math.inf
        for index in sorted(grouped, reverse=True):
            words, owner = parts[index]
            onset = results[index]["onset"]
            results[index]["words"] = word_times(words, letter_times(grouped[index], owner, onset, start, lag, voice), max(onset, limit), voice)
            limit = onset
    return results


def phone_error_rate(log_probs, targets):
    flat = [token for target in targets for token in target]
    if log_probs is None or not flat:
        return None
    greedy = torch.unique_consecutive(log_probs.argmax(-1))
    return Levenshtein.distance(flat, greedy[greedy != 0].tolist()) / len(flat)


class Aligner:
    def __init__(self, model, device="cpu", batch_size=4, dtype=None, voice=None):
        self.model = model.eval()
        self.voice = voice
        self.dtype = dtype
        self.device = torch.device(device)
        self.extract = model.extractor()
        self.vocab = model.vocab
        self.batch_size = batch_size

    def encode(self, text, language):
        return self.vocab.encode(line_target(text, self.vocab.kind, language, self.vocab.lexicon))

    def run(self, audio, lines, start, end, language, timing="lrc", words=False):
        lag = timed_lag(self.model, timing)
        samples = load_samples(audio)
        first = max(int(round(start * SAMPLE_RATE)), 0)
        last = len(samples) if end is None else min(int(round(end * SAMPLE_RATE)), len(samples))
        span = samples[first:last]
        if self.vocab.kind == "phone" and language is None:
            language = song_language(lines)
        targets = [self.encode(line, language) for line in lines]
        parts = None
        if words:
            from vocalrc.words import assign

            encode = cache(lambda piece: self.encode(piece, language))
            phone = (lambda token: self.vocab.chars[token - 1]) if self.vocab.kind == "phone" else None
            parts = [assign(line.strip(), target, encode, phone) for line, target in zip(lines, targets)]
        if not len(span) or not any(targets):
            return [blank() for _ in lines], targets, None, language
        heard = []
        hear = (lambda states: heard.append(self.voice(states) > 0)) if words and self.voice is not None else None
        log_probs = song_log_probs(self.model, span, self.extract, self.device, self.batch_size, self.dtype, hear)
        voice = None
        if heard:
            early = 0.0 if timing == "voice" else getattr(self.model, "voice_lead", None) or 0.0
            voice = Voice(torch.cat(heard).flatten()[: len(log_probs)].tolist(), first / SAMPLE_RATE - early)
        return line_spans(log_probs, targets, first / SAMPLE_RATE, lag, parts, voice), targets, log_probs, language

    def align_lines(self, audio, lines, start=0.0, end=None, language=None, timing="lrc", words=False):
        spans = self.run(audio, lines, start, end, language, timing, words)[0]
        return [{"words": [], **span} for span in spans] if words else spans

    def align_request(self, audio, lines, start=0.0, end=None, language=None, timing="lrc", words=False):
        spans, targets, log_probs, language = self.run(audio, lines, start, end, language, timing, words)
        return {
            "lines": spans,
            "targets": self.vocab.kind,
            "language": language if self.vocab.kind == "phone" else song_language(lines),
            "phone_error_rate": phone_error_rate(log_probs, targets),
        }


class StubAligner:
    def __init__(self, onsets=None, confidence=1.0):
        self.onsets = None if onsets is None else list(onsets)
        self.confidence = confidence

    def score(self, index, onset):
        if onset is None:
            return 0.0
        if isinstance(self.confidence, (list, tuple)):
            return float(self.confidence[index])
        return float(self.confidence)

    def align_lines(self, audio, lines, start=0.0, end=None, language=None, timing="lrc"):
        limit = audio_seconds(audio) if end is None else end
        if self.onsets is None:
            step = max(limit - start, 0.0) / len(lines) if lines else 0.0
            starts = [round(start + index * step, 3) for index in range(len(lines))]
        else:
            starts = [self.onsets[index] if index < len(self.onsets) else None for index in range(len(lines))]
        results = []
        for index, onset in enumerate(starts):
            if onset is None:
                results.append(blank())
                continue
            following = [value for value in starts[index + 1 :] if value is not None]
            stop = following[0] if following else limit
            results.append({"onset": onset, "end": round(stop, 3), "confidence": self.score(index, onset)})
        return results


def load_model(path, device="cpu"):
    path = Path(path)
    if (path / JOINT_META).is_file():
        from vocalrc.joint import JointModel

        model = JointModel.load(path, device)
        if not getattr(model, "ctc_trained", True):
            raise ValueError(f"{path} has no trained alignment head")
    else:
        from vocalrc.model import VocaLRC

        model = VocaLRC.load(path, device=device)
    if model.vocab.kind == "phone":
        from vocalrc import phones

        phones.load_lexicon(model.vocab.lexicon)
    model.onset_lag = read_lag(path)
    model.voice_lead = read_voice_lead(path)
    return model


def strip_decoder(model, device):
    model.whisper.model.decoder = None
    model.whisper.proj_out = None
    if torch.device(device).type != "cuda":
        return None
    model.whisper.model.encoder.half()
    return torch.float16


def load_voice(path, model, device):
    head = VoiceHead.load(path)
    if head is None:
        return None
    if (head.base, head.proj.in_features) != (model.base, model.whisper.config.d_model):
        raise ValueError(f"{path} holds a voice detector for another base encoder")
    return head.to(device)


def load_aligner(path, device="cpu", align_only=False, batch_size=4):
    if not align_only:
        model = load_model(path, device)
        return Aligner(model, device, batch_size, voice=load_voice(path, model, device))
    model = load_model(path, "cpu")
    dtype = strip_decoder(model, device)
    return Aligner(model.to(device), device, batch_size, dtype, load_voice(path, model, device))


def checkpoint_meta(path):
    path = Path(path)
    for name in (JOINT_META, META):
        if (path / name).is_file():
            return json.loads((path / name).read_text(encoding="utf-8"))
    raise ValueError(f"{path} is not a model directory: it has neither {JOINT_META} nor {META}")


def check_pair(primary, phone):
    first, second = checkpoint_meta(primary), checkpoint_meta(phone)
    if first.get("targets", "kana") != "kana":
        raise ValueError(f"{primary} has {first['targets']} targets; the primary model of two heads must be a kana model")
    if second.get("targets", "kana") != "phone":
        raise ValueError(f"{phone} has {second.get('targets', 'kana')} targets; --phone-model needs a phone model")
    if first.get("base") != second.get("base"):
        raise ValueError(f"{primary} and {phone} were trained on different base encoders: {first.get('base')} vs {second.get('base')}")
    for path, meta in ((primary, first), (phone, second)):
        if meta.get("unfreeze_top", 0) or not meta.get("freeze_encoder", True):
            raise ValueError(f"{path} trained its own encoder layers, so it cannot share the encoder of the other model")
        if not meta.get("ctc", True):
            raise ValueError(f"{path} has no trained alignment head")
    from vocalrc import phones

    try:
        phones.load_lexicon(second.get("lexicon"))
    except (RuntimeError, ValueError) as error:
        raise ValueError(f"{phone} needs the {second.get('lexicon')} lexicon, which cannot be loaded: {error}") from error
    weights = Path(phone) / WEIGHTS
    if not weights.is_file():
        raise ValueError(f"{phone} has no {WEIGHTS}")
    encoder = [key for key in torch.load(weights, map_location="cpu", weights_only=True) if key.startswith(ENCODER_KEYS)]
    if encoder:
        raise ValueError(f"{weights} holds {len(encoder)} encoder tensors; a shared phone head may only hold ctc_body/ctc_head weights")


def share_encoder(path, aligner):
    meta = checkpoint_meta(path)
    state = torch.load(Path(path) / WEIGHTS, map_location="cpu", weights_only=True)
    model = VocaLRC(aligner.model.whisper, Vocab.from_meta(meta), meta.get("base"), ctc_only=True, **head_options(meta))
    head = {key: value for key, value in state.items() if key.startswith(HEAD_KEYS)}
    missing = [key for key in model.load_state_dict(head, strict=False).missing_keys if key.startswith(HEAD_KEYS)]
    if missing:
        raise ValueError(f"{path} lacks head weights: {', '.join(missing)}")
    model.onset_lag = read_lag(path)
    model.voice_lead = read_voice_lead(path)
    dtype = aligner.model.ctc_head.weight.dtype
    for module in (model.ctc_body, model.ctc_head):
        if module is not None:
            module.to(aligner.device, dtype)
    voice = load_voice(path, model, aligner.device)
    return Aligner(model, aligner.device, aligner.batch_size, aligner.dtype, aligner.voice if voice is None else voice)
