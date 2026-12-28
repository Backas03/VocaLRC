import re
import unicodedata
from functools import lru_cache

WORD = re.compile(r"[A-Za-z]+(?:'[A-Za-z]+)*")
SYLLABLES = re.compile(r"(?:[bdfghjkmnprstwyz]?[aiueo])+n?")
HIRAGANA_FIRST = "ぁ"
HIRAGANA_LAST = "ゖ"
SHIFT = 0x60
LONGEST = 64
QUOTES = str.maketrans("’‘", "''")
LETTERS = {
    "a": "エー", "b": "ビー", "c": "シー", "d": "ディー", "e": "イー", "f": "エフ", "g": "ジー", "h": "エイチ", "i": "アイ",
    "j": "ジェー", "k": "ケー", "l": "エル", "m": "エム", "n": "エヌ", "o": "オー", "p": "ピー", "q": "キュー", "r": "アール",
    "s": "エス", "t": "ティー", "u": "ユー", "v": "ブイ", "w": "ダブリュー", "x": "エックス", "y": "ワイ", "z": "ゼット",
}
COMMON = {
    "a": "あ", "i": "あい", "the": "ざ", "to": "とぅー", "we": "うぃー", "me": "みー", "my": "まい", "is": "いず", "it": "いっと",
    "oh": "おー", "ah": "あー", "uh": "あー", "yeah": "いぇー", "hey": "へい", "wow": "わう", "baby": "べいびー", "of": "おぶ",
    "are": "あー", "your": "よあ", "do": "どぅー", "dont": "どんと", "cant": "きゃんと", "im": "あいむ", "its": "いっつ",
    "one": "わん", "two": "つー", "what": "わっと", "who": "ふー", "why": "わい", "now": "なう", "how": "はう", "by": "ばい",
    "friends": "ふれんず", "friend": "ふれんど", "goodbye": "ぐっばい", "woah": "うぉー", "whoa": "うぉー", "ooh": "うー",
    "gonna": "がな", "wanna": "わな", "gotta": "がった", "night": "ないと", "light": "らいと", "right": "らいと",
    "world": "わーるど", "girl": "がーる", "heart": "はーと", "there": "ぜあ", "here": "ひあ", "were": "わー", "was": "わず",
    "hmm": "んー", "hm": "んー", "mm": "んー", "mmm": "んー", "shh": "しー", "sh": "しー", "u": "ゆー", "he": "ひー", "she": "しー", "be": "びー",
    "have": "はぶ", "give": "ぎぶ", "live": "りぶ", "come": "かむ", "some": "さむ", "said": "せっど", "they": "ぜい",
}
RULES = [
    (r"tion", "shon"), (r"sion", "jon"), (r"ture$", "cha-"), (r"ough", "o-"), (r"augh", "o-"), (r"igh", "ai"),
    (r"ph", "f"), (r"ck", "k"), (r"qu", "kw"), (r"x", "ks"), (r"wh", "w"), (r"th", "s"), (r"c(?=[eiy])", "s"), (r"c(?!h)", "k"),
    (r"([^aeiou])y$", r"\1i-"), (r"^y(?=[aeiou])", "Y"), (r"ay", "ei"), (r"ey", "i-"), (r"oy", "oi"), (r"y", "i"),
    (r"a([^aeiou])e$", r"ei\1"), (r"i([^aeiou])e$", r"ai\1"), (r"o([^aeiou])e$", r"o-\1"), (r"u([^aeiou])e$", r"u-\1"),
    (r"([^aeiou])e$", r"\1"), (r"ee", "i-"), (r"ea", "i-"), (r"oo", "u-"), (r"ou", "au"), (r"ow", "au"), (r"ai", "ei"), (r"oa", "o-"),
    (r"er$", "a-"), (r"or$", "o-"), (r"ar$", "a-"), (r"ir", "a-"), (r"ur", "a-"), (r"er(?=[^aeiou])", "a-"), (r"ar(?=[^aeiou])", "a-"), (r"or(?=[^aeiou])", "o-"),
    (r"l", "r"), (r"v", "b"), (r"([bdfgkmprstz])\1", r"\1"),
]
ONSETS = ["sh", "ch", "ts", "kw", "k", "s", "t", "n", "h", "m", "Y", "r", "w", "g", "z", "d", "b", "p", "f", "j"]
TABLE = {
    "": "あいうえお", "k": "かきくけこ", "s": "さしすせそ", "t": ["た", "てぃ", "とぅ", "て", "と"], "n": "なにぬねの", "h": "はひふへほ",
    "m": "まみむめも", "Y": ["や", "い", "ゆ", "いぇ", "よ"], "r": "らりるれろ", "w": ["わ", "うぃ", "う", "うぇ", "うぉ"],
    "g": "がぎぐげご", "z": "ざじずぜぞ", "d": ["だ", "でぃ", "どぅ", "で", "ど"], "b": "ばびぶべぼ", "p": "ぱぴぷぺぽ",
    "f": ["ふぁ", "ふぃ", "ふ", "ふぇ", "ふぉ"], "j": ["じゃ", "じ", "じゅ", "じぇ", "じょ"], "sh": ["しゃ", "し", "しゅ", "しぇ", "しょ"],
    "ch": ["ちゃ", "ち", "ちゅ", "ちぇ", "ちょ"], "ts": ["つぁ", "つぃ", "つ", "つぇ", "つぉ"], "kw": ["くぁ", "くぃ", "く", "くぇ", "くぉ"],
}
FILL = {"t": "o", "d": "o", "ch": "i", "j": "i", "sh": "u"}
VOWELS = "aiueo"


def spelled(word):
    return "".join(LETTERS[letter] for letter in word)


def katakana(text):
    return "".join(chr(ord(ch) + SHIFT) if HIRAGANA_FIRST <= ch <= HIRAGANA_LAST else ch for ch in text)


def transliterate(word):
    if word in COMMON:
        return COMMON[word]
    text = word
    for pattern, replacement in RULES:
        text = re.sub(pattern, replacement, text)
    out = []
    position = 0
    while position < len(text):
        if text[position] == "-":
            out.append("ー")
            position += 1
            continue
        onset = next((item for item in ONSETS if text.startswith(item, position)), "")
        position += len(onset)
        following = text[position] if position < len(text) else ""
        if following and following in VOWELS:
            out.append(TABLE[onset][VOWELS.index(following)])
            position += 1
        elif onset == "n" or (onset == "m" and following in ("b", "p")):
            out.append("ん")
        elif onset:
            out.append(TABLE[onset][VOWELS.index(FILL.get(onset, "u"))])
        else:
            position += 1
    return "".join(out)


@lru_cache(maxsize=1)
def lookup():
    try:
        import alkana
    except ImportError:
        return None
    return alkana.get_kana


def dictionary(word):
    find = lookup()
    return find(word) if find else None


def is_initialism(raw):
    plain = raw.lower()
    if not set(plain) & set(VOWELS) and "y" not in plain[1:]:
        return True
    return raw.isupper() and len(raw) <= 4 and not SYLLABLES.fullmatch(plain)


def reading(raw):
    lowered = raw.lower()
    plain = lowered.replace("'", "")
    found = dictionary(lowered) or dictionary(plain)
    if found:
        return found
    if plain in COMMON:
        return katakana(COMMON[plain])
    if is_initialism(raw.replace("'", "")):
        return spelled(plain)
    return katakana(transliterate(plain)) or spelled(plain)


def rewrite(text, known):
    def swap(match):
        raw = match.group()
        if len(raw) > LONGEST or known(raw.replace("'", "").lower()):
            return raw
        return reading(raw)

    return WORD.sub(swap, unicodedata.normalize("NFKC", text).translate(QUOTES))
