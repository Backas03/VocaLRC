import re
import unicodedata
from functools import lru_cache
from pathlib import Path

from vocalrc import english, g2p

CMUDICT = Path(__file__).with_name("cmudict.dict")
VARIANT = re.compile(r"\(\d+\)$")
INVENTORY = "aeiouʌɯəæɚjwpbtdkgszʃʒhfvmnŋɴɾɹlθðʔ"
SYMBOLS = frozenset(INVENTORY)
LANGUAGES = ("ja", "ko", "en")
JA = {
    "a": "a", "i": "i", "u": "u", "e": "e", "o": "o", "A": "a", "I": "i", "U": "u", "E": "e", "O": "o",
    "N": "ɴ", "cl": "ʔ", "b": "b", "d": "d", "f": "f", "g": "g", "h": "h", "k": "k", "m": "m", "n": "n", "p": "p",
    "r": "ɾ", "s": "s", "t": "t", "v": "v", "w": "w", "y": "j", "z": "z", "sh": "ʃ", "ch": "tʃ", "ts": "ts", "j": "dʒ",
    "by": "bj", "dy": "dj", "fy": "fj", "gy": "gj", "hy": "hj", "ky": "kj", "my": "mj", "ny": "nj", "py": "pj", "ry": "ɾj",
    "ty": "tj", "gw": "gw", "kw": "kw",
}
ARPABET = {
    "AA": "a", "AE": "æ", "AH": "ə", "AO": "o", "AW": "au", "AY": "ai", "EH": "e", "ER": "ɚ", "EY": "ei", "IH": "i",
    "IY": "i", "OW": "ou", "OY": "oi", "UH": "u", "UW": "u", "B": "b", "CH": "tʃ", "D": "d", "DH": "ð", "F": "f",
    "G": "g", "HH": "h", "JH": "dʒ", "K": "k", "L": "l", "M": "m", "N": "n", "NG": "ŋ", "P": "p", "R": "ɹ", "S": "s",
    "SH": "ʃ", "T": "t", "TH": "θ", "V": "v", "W": "w", "Y": "j", "Z": "z", "ZH": "ʒ",
}
KO_LEADS = ["k", "k", "n", "t", "t", "ɾ", "m", "p", "p", "s", "s", "", "tʃ", "tʃ", "tʃ", "k", "t", "p", "h"]
KO_VOWELS = ["a", "e", "ja", "je", "ʌ", "e", "jʌ", "je", "o", "wa", "we", "we", "jo", "u", "wʌ", "we", "wi", "ju", "ɯ", "ɯi", "i"]
KO_CODAS = ["", "k", "k", "k", "n", "n", "n", "t", "l", "k", "m", "l", "l", "l", "p", "l", "m", "p", "p", "t", "t", "ŋ", "t", "t", "k", "t", "p", "t"]
KO_LIAISON = [
    ("", ""), ("", "k"), ("", "k"), ("k", "s"), ("", "n"), ("n", "tʃ"), ("", "n"), ("", "t"), ("", "ɾ"), ("l", "k"),
    ("l", "m"), ("l", "p"), ("l", "s"), ("l", "t"), ("l", "p"), ("", "ɾ"), ("", "m"), ("", "p"), ("p", "s"), ("", "s"),
    ("", "s"), ("ŋ", ""), ("", "tʃ"), ("", "tʃ"), ("", "k"), ("", "t"), ("", "p"), ("", ""),
]
NASAL = {"k": "ŋ", "t": "n", "p": "m"}
CLOSED = ("k", "t", "p", "m", "ŋ")
HANGUL_FIRST = 0xAC00
HANGUL_LAST = 0xD7A3
LEAD_NIEUN = 2
LEAD_RIEUL = 5
LEAD_MIEUM = 6
LEAD_IEUNG = 11
LEAD_HIEUH = 18
TAIL_NIEUN_CIEUC = 5
TAIL_TIKEUT = 7
TAIL_CIEUC = 22
TAIL_CHIEUCH = 23
TAIL_THIEUTH = 25
TAIL_HIEUH = 27
DIGITS = ["zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine"]
KO_DIGITS = "영일이삼사오육칠팔구"
KO_UNITS = ((1000, "천"), (100, "백"), (10, "십"))
LATIN = "A-Za-zÀ-ɏ"
KANA = "々-〇ぁ-ゟ゠-ヿㇰ-ㇿ㐀-䶿一-鿿豈-﫿"
RUNS = re.compile(rf"(?P<ko>[가-힣]+)|(?P<ja>[0-9{KANA}]*[{KANA}][0-9{KANA}]*)|(?P<en>'?[{LATIN}]+(?:['\-][{LATIN}]+)*'?)|(?P<num>[0-9]+)")
KANA_LETTER = re.compile(r"[\u3041-\u3096\u30a1-\u30fa\u31f0-\u31ff\uff66-\uff6f\uff71-\uff9d]")
HANGUL = re.compile(r"[가-힣ᄀ-ᇿ㄰-㆏]")
KANJI = re.compile(r"[々㐀-䶿一-鿿豈-﫿]")
WORD = re.compile(r"'?[A-Za-z]+(?:['\-][A-Za-z]+)*'?")
STRESS = re.compile(r"\d")
MIN_SHARE = 0.1


def inventory():
    return sorted(INVENTORY)


@lru_cache(maxsize=1)
def cmudict_lexicon():
    if not CMUDICT.is_file():
        raise RuntimeError(f"the cmudict lexicon needs {CMUDICT}: restore the file or use --lexicon kana")
    lexicon = {}
    for row in CMUDICT.read_text(encoding="utf-8").splitlines():
        word, *sounds = row.split("#")[0].split()
        lexicon.setdefault(VARIANT.sub("", word), sounds)
    return lexicon


def load_lexicon(name):
    if name == "kana":
        return {}
    if name == "cmudict":
        return cmudict_lexicon()
    raise ValueError(f"unknown lexicon {name!r}")


def infer(lines):
    kana = sum(bool(KANA_LETTER.search(line)) for line in lines)
    hangul = sum(bool(HANGUL.search(line)) for line in lines)
    lettered = sum(any(ch.isalpha() for ch in line) for line in lines)
    if not kana and not hangul:
        return "ja" if any(KANJI.search(line) for line in lines) else "en"
    if max(kana, hangul) / max(lettered, 1) < MIN_SHARE:
        return "en"
    return "ja" if kana >= hangul else "ko"


def japanese(text):
    return "".join(JA.get(token, "") for token in g2p.openjtalk().g2p(text).split())


def palatal(vowel):
    return KO_VOWELS[vowel] == "i" or KO_VOWELS[vowel].startswith("j")


def korean(text):
    codes = [ord(ch) - HANGUL_FIRST for ch in text if HANGUL_FIRST <= ord(ch) <= HANGUL_LAST]
    out = []
    carry = None
    for index, code in enumerate(codes):
        lead, vowel, tail = code // 588, code % 588 // 28, code % 28
        following = codes[index + 1] // 588 if index + 1 < len(codes) else None
        softened = following in (LEAD_IEUNG, LEAD_HIEUH) and palatal(codes[index + 1] % 588 // 28)
        onset = KO_LEADS[lead] if carry is None else carry
        nucleus = KO_VOWELS[vowel].removeprefix("j") if onset == "tʃ" else KO_VOWELS[vowel]
        carry = None
        coda = ""
        if tail and following == LEAD_IEUNG:
            coda, carry = KO_LIAISON[tail]
            if carry == "t" and softened:
                carry = "tʃ"
        elif tail:
            coda = KO_CODAS[tail]
            if tail == TAIL_HIEUH and following is not None:
                coda = "n" if following == LEAD_NIEUN else ""
            elif following == LEAD_RIEUL and coda == "n":
                coda, carry = "l", "l"
            elif following in (LEAD_NIEUN, LEAD_RIEUL) and coda == "l":
                carry = "l"
            elif following == LEAD_RIEUL and coda in CLOSED:
                coda, carry = NASAL.get(coda, coda), "n"
            elif following in (LEAD_NIEUN, LEAD_MIEUM) and coda in NASAL:
                coda = NASAL[coda]
            elif following == LEAD_HIEUH and tail in (TAIL_NIEUN_CIEUC, TAIL_CIEUC, TAIL_CHIEUCH):
                coda, carry = ("n" if tail == TAIL_NIEUN_CIEUC else ""), "tʃ"
            elif following == LEAD_HIEUH and tail in (TAIL_TIKEUT, TAIL_THIEUTH) and softened:
                coda, carry = "", "tʃ"
            elif following == LEAD_HIEUH and coda in NASAL:
                carry, coda = coda, ""
        out.append(onset + nucleus + coda)
    return "".join(out)


def sino_korean(digits):
    if len(digits) > 4 or (len(digits) > 1 and digits.startswith("0")):
        return "".join(KO_DIGITS[int(digit)] for digit in digits)
    number = int(digits)
    if not number:
        return KO_DIGITS[0]
    out = []
    for size, unit in KO_UNITS:
        count, number = divmod(number, size)
        if count:
            out.append(("" if count == 1 else KO_DIGITS[count]) + unit)
    if number:
        out.append(KO_DIGITS[number])
    return "".join(out)


def arpabet(pronunciation):
    return "".join(ARPABET.get(STRESS.sub("", phone.upper()), "") for phone in pronunciation)


def entry(raw, lexicon):
    lower = raw.lower()
    bare = lower.strip("'")
    keys = [lower, bare]
    if lower.endswith("in'"):
        keys.append(bare + "g")
    keys.append(bare.replace("'", "").replace("-", ""))
    for key in keys:
        if key in lexicon:
            return lexicon[key]
    return None


def word(raw, lexicon):
    found = entry(raw, lexicon)
    if found is not None:
        return arpabet(found)
    parts = [part for part in raw.split("-") if part.strip("'")]
    if len(parts) > 1:
        return "".join(word(part, lexicon) for part in parts)
    bare = raw.strip("'")
    flat = bare.replace("'", "")
    if not flat:
        return ""
    if english.is_initialism(flat):
        return japanese(english.spelled(flat.lower()))
    return japanese(english.reading(bare))


def en(text, lexicon=None):
    lexicon = {} if lexicon is None else lexicon
    folded = unicodedata.normalize("NFKD", unicodedata.normalize("NFKC", text).translate(english.QUOTES))
    plain = "".join(ch for ch in folded if not unicodedata.combining(ch))
    return "".join(word(match.group(), lexicon) for match in WORD.finditer(plain))


def phones(text, language, lexicon=None):
    if language not in LANGUAGES:
        raise ValueError(f"unknown language {language!r}")
    latin = {} if language == "ja" or lexicon is None else lexicon
    folded = unicodedata.normalize("NFKC", text).translate(english.QUOTES)
    out = []
    for match in RUNS.finditer(folded):
        piece = match.group()
        if match.lastgroup == "ko":
            out.append(korean(piece))
        elif match.lastgroup == "ja":
            out.append(japanese(piece))
        elif match.lastgroup == "en":
            out.append(en(piece, latin))
        elif language == "en":
            out.append(en(" ".join(DIGITS[int(digit)] for digit in piece), latin))
        elif language == "ko":
            out.append(korean(sino_korean(piece)))
        else:
            out.append(japanese(piece))
    return "".join(ch for ch in "".join(out) if ch in SYMBOLS)


def ja(text, lexicon=None):
    return phones(text, "ja", lexicon)


def ko(text, lexicon=None):
    return phones(text, "ko", lexicon)
