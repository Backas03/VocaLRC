import unicodedata
from functools import lru_cache

from vocalrc import english, hangul
from vocalrc.text import fold

SILENT = {"pau", "sil"}
KATAKANA_FIRST = 0x30A1
KATAKANA_LAST = 0x30F6
SHIFT = 0x60


def openjtalk():
    import pyopenjtalk

    return pyopenjtalk


def hiragana(text):
    return "".join(chr(ord(ch) - SHIFT) if KATAKANA_FIRST <= ord(ch) <= KATAKANA_LAST else ch for ch in text)


def lines(text):
    return [row for row in fold(text).splitlines() if row.strip()]


def kana(text):
    reading = "".join(openjtalk().g2p(row, kana=True) for row in lines(text))
    return "".join(ch for ch in hiragana(reading) if ch.isalnum())


@lru_cache(maxsize=65536)
def known_word(word):
    reading = openjtalk().g2p(word, kana=True)
    katakana = all(KATAKANA_FIRST <= ord(ch) <= KATAKANA_LAST or ch == "ー" for ch in reading)
    return bool(reading) and katakana and reading != english.spelled(word)


def sung_kana(text):
    out = []
    for piece, korean in hangul.pieces(unicodedata.normalize("NFC", text)):
        if korean:
            out.append(hangul.kana(piece))
        elif piece.strip():
            out.append(kana(english.rewrite(piece, known_word)))
    return "".join(out)


def phonemes(text):
    units = [unit for row in lines(text) for unit in openjtalk().g2p(row).split() if unit not in SILENT]
    return " ".join(units)
