import re

FIRST = 0xAC00
LAST = 0xD7A3
RUN = re.compile(r"[가-힣]+")
LEADS = ["k", "k", "n", "t", "t", "r", "m", "p", "p", "s", "s", "", "ch", "ch", "ch", "k", "t", "p", "h"]
VOWELS = ["a", "e", "ya", "ye", "o", "e", "yo", "ye", "o", "wa", "we", "we", "yo", "u", "wo", "we", "wi", "yu", "u", "ui", "i"]
TAILS = ["", "っ", "っ", "っ", "ん", "ん", "ん", "っ", "る", "る", "る", "る", "る", "る", "る", "る", "ん", "っ", "っ", "っ", "っ", "ん", "っ", "っ", "っ", "っ", "っ", "っ"]
ROWS = {
    "": "あいうえお", "k": "かきくけこ", "s": "さしすせそ", "t": ["た", "ち", "つ", "て", "と"], "n": "なにぬねの", "h": "はひふへほ",
    "m": "まみむめも", "r": "らりるれろ", "p": "ぱぴぷぺぽ", "ch": ["ちゃ", "ち", "ちゅ", "ちぇ", "ちょ"],
}
ORDER = "aiueo"
GLIDE_Y = {"a": "ゃ", "u": "ゅ", "o": "ょ", "e": "ぇ"}
GLIDE_W = {"a": "ぁ", "e": "ぇ", "o": "ぉ", "i": "ぃ"}
BARE_Y = {"a": "や", "u": "ゆ", "o": "よ", "e": "いぇ"}
BARE_W = {"a": "わ", "e": "うぇ", "o": "うぉ", "i": "うぃ"}


def mora(lead, vowel):
    if vowel == "ui":
        return mora(lead, "u") + "い"
    if len(vowel) == 1:
        return ROWS[lead][ORDER.index(vowel)]
    glide, core = vowel
    if glide == "y":
        if not lead:
            return BARE_Y[core]
        if lead == "ch":
            return ROWS["ch"][ORDER.index(core)]
        return ROWS[lead][1] + GLIDE_Y[core]
    if not lead:
        return BARE_W[core]
    return ROWS[lead][2] + GLIDE_W[core]


def kana(text):
    out = []
    for ch in text:
        code = ord(ch) - FIRST
        if 0 <= code <= LAST - FIRST:
            out.append(mora(LEADS[code // 588], VOWELS[code % 588 // 28]) + TAILS[code % 28])
    return "".join(out)


def pieces(text):
    out = []
    position = 0
    for match in RUN.finditer(text):
        if match.start() > position:
            out.append((text[position:match.start()], False))
        out.append((match.group(), True))
        position = match.end()
    if position < len(text):
        out.append((text[position:], False))
    return out
