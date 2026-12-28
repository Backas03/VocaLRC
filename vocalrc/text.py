import re
import unicodedata
from functools import lru_cache

CHUNK = re.compile(r"\S+")


def fold(text):
    return unicodedata.normalize("NFKC", text).lower()


def normalize(text):
    return "".join(ch for ch in fold(text) if ch.isalnum())


@lru_cache(maxsize=1)
def converter():
    import pykakasi

    return pykakasi.kakasi()


def kana_sources(folded):
    chars = []
    sources = []

    def keep(start, end, base, body):
        for index in range(start, end):
            if body[index].isalnum():
                chars.append(body[index])
                sources.append(base + index)

    for chunk in CHUNK.finditer(folded):
        body = chunk.group()
        base = chunk.start()
        cursor = 0
        for part in converter().convert(body):
            original = part["orig"]
            reading = part["hira"]
            found = body.find(original, cursor) if original else -1
            if found < 0:
                continue
            keep(cursor, found, base, body)
            cursor = found + len(original)
            if not reading:
                keep(found, cursor, base, body)
                continue
            for index, ch in enumerate(reading):
                if ch.isalnum():
                    chars.append(ch)
                    sources.append(base + found + index * len(original) // len(reading))
        keep(cursor, len(body), base, body)
    return "".join(chars), sources


def plain_sources(folded):
    chars = []
    sources = []
    for index, ch in enumerate(folded):
        if ch.isalnum():
            chars.append(ch)
            sources.append(index)
    return "".join(chars), sources


def phonetic_sources(folded, language):
    return kana_sources(folded) if language == "ja" else plain_sources(folded)


def kana(text):
    return kana_sources(fold(text))[0]
