import re
from dataclasses import dataclass

TIME_TAG = re.compile(r"\[(\d{1,3}):(\d{2})(?:[.:](\d{1,3}))?\]")
WORD_TAG = re.compile(r"<\d{1,3}:\d{2}(?:[.:]\d{1,3})?>")
META_LINE = re.compile(r"^\s*\[[A-Za-z#][^\]:]*:[^\]]*\]\s*$")
OFFSET_LINE = re.compile(r"^\s*\[offset:\s*([+-]?\d+)\s*\]\s*$", re.IGNORECASE)


@dataclass(frozen=True)
class Line:
    start: float
    text: str


def tag_seconds(match):
    fraction = match.group(3) or ""
    seconds = int(match.group(1)) * 60 + int(match.group(2))
    return seconds + (int(fraction) / 10 ** len(fraction) if fraction else 0.0)


def parse(text):
    lines = []
    earlier = 0.0
    for raw in text.splitlines():
        offset = OFFSET_LINE.match(raw)
        if offset:
            earlier = int(offset.group(1)) / 1000
            continue
        if META_LINE.match(raw):
            continue
        tags = list(TIME_TAG.finditer(raw))
        if not tags:
            continue
        body = WORD_TAG.sub("", TIME_TAG.sub("", raw)).strip()
        if not any(ch.isalnum() for ch in body):
            continue
        for tag in tags:
            lines.append(Line(tag_seconds(tag), body))
    shifted = [Line(max(0.0, line.start - earlier), line.text) for line in lines] if earlier else lines
    return sorted(shifted, key=lambda line: line.start)


def stamp(seconds):
    minutes, rest = divmod(round(seconds * 100), 6000)
    return f"{minutes:02d}:{rest // 100:02d}.{rest % 100:02d}"


def render(lines):
    rows = []
    for line in lines:
        text = line["text"].strip()
        if not text:
            continue
        if line["onset"] is None:
            rows.append(text)
            continue
        words = line.get("words")
        if words:
            text = "".join(f"<{stamp(word['onset'])}>{word['text']}" for word in words) + f"<{stamp(words[-1]['end'])}>"
        rows.append(f"[{stamp(line['onset'])}]{text}")
    return "".join(row + "\n" for row in rows)


def plain(lines):
    return "\n".join(line.text for line in lines)
