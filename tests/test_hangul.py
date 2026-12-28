import unicodedata

import pytest

from vocalrc import hangul


def test_syllables_become_the_nearest_kana():
    assert hangul.kana("보고") == "ぽこ"
    assert hangul.kana("싶다") == "しった"
    assert hangul.kana("사랑") == "さらん"
    assert hangul.kana("별") == "ぴょる"
    assert hangul.kana("의") == "うい"
    assert hangul.kana("워") == "うぉ"
    assert hangul.kana("과") == "くぁ"
    assert hangul.kana("져") == "ちょ"


def test_other_characters_are_dropped_by_kana():
    assert hangul.kana("가 a 1 나") == "かな"
    assert hangul.kana("") == ""


def test_pieces_split_korean_runs_from_the_rest():
    assert hangul.pieces("널 love 해") == [("널", True), (" love ", False), ("해", True)]
    assert hangul.pieces("hello") == [("hello", False)]
    assert hangul.pieces("") == []


def test_sung_kana_reads_korean_and_keeps_other_text_as_before():
    pytest.importorskip("pyopenjtalk")
    from vocalrc import g2p

    assert g2p.sung_kana("보고 싶다") == "ぽこしった"
    assert g2p.sung_kana(unicodedata.normalize("NFD", "보고 싶다")) == "ぽこしった"
    assert g2p.sung_kana("朝を待つ") == g2p.kana("朝を待つ")
    assert g2p.sung_kana("널 love 해") == "のる" + g2p.kana("love") + "へ"
