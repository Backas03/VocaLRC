from rapidfuzz.distance import Levenshtein

from vocalrc.text import kana, normalize


def levenshtein(source, target):
    return Levenshtein.distance(source, target)


def error_rate(reference, hypothesis):
    if not reference:
        return None
    return levenshtein(reference, hypothesis) / len(reference)


def cer(reference, hypothesis):
    return error_rate(normalize(reference), normalize(hypothesis))


def kana_cer(reference, hypothesis):
    return error_rate(kana(reference), kana(hypothesis))
