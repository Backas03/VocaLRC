import re
import unicodedata

from rapidfuzz.distance import Levenshtein

from vocalrc import g2p
from vocalrc.phones import KANA, LATIN

CHUNK = re.compile(r"\S+")
JAPANESE = re.compile(rf"[{KANA}\uff66-\uff9f]")
RUNS = re.compile(rf"(?P<ko>[가-힣]+)|(?P<en>[{LATIN}]+(?:['’\-][{LATIN}]+)*)|(?P<ja>[^가-힣{LATIN}]+)")
OPENING = ("Ps", "Pi")
SMALL = "ぁぃぅぇぉゃゅょゎァィゥェォャュョヮ\u3099\u309a\uff67-\uff6e\uff9e\uff9f"
WIDE = rf"{LATIN}\uff21-\uff3a\uff41-\uff5a\u1e00-\u1eff\u0300-\u036f"
LETTER = re.compile(rf"[{KANA}\uff66-\uff9f][{SMALL}]*|[{WIDE}'’\-]+|\d+|[\u1100-\u115f][\u1160-\u11a7]*[\u11a8-\u11ff]*|.", re.S)
SPELLED = re.compile(rf"[{WIDE}]")
SOUNDS = {**dict.fromkeys("aeiouæəɚʌɯ", "a"), "z": "s", "ʃ": "s", "ʒ": "s", "θ": "t", "ð": "t", "ŋ": "n", "ɴ": "n", "ɹ": "r", "ɾ": "r"}
SPELLINGS = {**SOUNDS, "c": "k", "q": "k", "x": "k", "j": "s", "y": "a"}


def morphemes(text):
    try:
        return [unicodedata.normalize("NFKC", item["string"]) for item in g2p.openjtalk().run_frontend(text)]
    except (ImportError, RuntimeError):
        return [text]


def landing(blocks, position):
    kept = [block.dest_start + position - block.src_start for block in blocks if block.tag == "equal" and block.src_start <= position <= block.src_end]
    return max(kept or [block.dest_end for block in blocks if block.src_end == position], default=0)


def japanese_cuts(text):
    folded = [(letter, index) for index, ch in enumerate(text) for letter in unicodedata.normalize("NFKC", ch)]
    plain = "".join(letter for letter, _ in folded)
    tokens = morphemes(plain)
    blocks = Levenshtein.opcodes("".join(tokens), plain)
    cuts = set()
    position = 0
    for token in tokens[:-1]:
        position += len(token)
        place = landing(blocks, position)
        if 0 < place < len(plain) and not (plain[place - 1].isdigit() and plain[place].isdigit()):
            cuts.add(folded[place][1])
    return cuts


def leans(ch):
    return unicodedata.category(unicodedata.normalize("NFKC", ch)[0]).startswith("M")


def split(text):
    cuts = {0}
    for chunk in CHUNK.finditer(text):
        cuts.add(chunk.start())
        if not JAPANESE.search(chunk.group()):
            continue
        for run in RUNS.finditer(chunk.group()):
            first = chunk.start() + run.start()
            cuts.add(first)
            if run.lastgroup == "ja":
                cuts.update(first + cut for cut in japanese_cuts(run.group()))
    edges = sorted(cut for cut in cuts if cut == 0 or not leans(text[cut])) + [len(text)]
    return [text[left:right] for left, right in zip(edges, edges[1:]) if left < right]


def owners(parts, whole):
    flat = [token for part in parts for token in part]
    owner = [index for index, part in enumerate(parts) for _ in part]
    if not flat:
        return [0] * len(whole)
    out = []
    for block in Levenshtein.opcodes(flat, whole):
        for step in range(block.dest_end - block.dest_start):
            source = max(block.src_start - 1, 0) if block.tag == "insert" else block.src_start + step
            out.append(owner[source])
    return out


def join(pieces, used):
    words = []
    held = ""
    for index, piece in enumerate(pieces):
        if index in used:
            words.append(held + piece)
            held = ""
        elif held or not words or unicodedata.category(piece[0]) in OPENING:
            held += piece
        else:
            words[-1] += piece
    if held and words:
        words[-1] += held
    return words


def share(pieces, parts, target):
    owner = owners(parts, target)
    rank = {index: place for place, index in enumerate(sorted(set(owner)))}
    return join(pieces, rank), [rank[index] for index in owner]


def spelling(text):
    out = []
    for ch in text:
        plain = unicodedata.normalize("NFKD", ch)[0].lower()
        if not plain.isalpha() or not SPELLED.match(ch):
            out.append([])
        elif plain == "y" and not any(out):
            out.append(["j"])
        else:
            out.append([SPELLINGS.get(plain, plain)])
    return out


def spell(pieces, holders, sounds):
    letters = []
    owner = []
    for index, piece in enumerate(pieces):
        own = [SOUNDS.get(sound, sound) for sound, holder in zip(sounds, holders) if holder == index]
        parts, inner = share(list(piece), spelling(piece), own) if SPELLED.search(piece) else ([piece], [0] * len(own))
        owner += [len(letters) + place for place in inner]
        letters += parts
    return letters, owner


def assign(text, target, encode, phone=None):
    texts = split(text)
    texts, owner = share(texts, [encode(word) for word in texts], target)
    words = []
    letters = []
    for index, word in enumerate(texts):
        sounds = [token for token, holder in zip(target, owner) if holder == index]
        pieces = LETTER.findall(word)
        pieces, holders = share(pieces, [encode(piece) for piece in pieces], sounds)
        if phone is not None:
            pieces, holders = spell(pieces, holders, [phone(token) for token in sounds])
        first = sum(map(len, words))
        words.append(pieces)
        letters += [first + holder for holder in holders]
    return words, letters
