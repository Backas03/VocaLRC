import pytest

from vocalrc import english


@pytest.fixture
def no_dictionary(monkeypatch):
    monkeypatch.setattr(english, "dictionary", lambda word: None)


def test_spelled_reads_each_letter_by_name():
    assert english.spelled("icbm") == "アイシービーエム"


def test_transliterate_reads_words_by_sound():
    assert english.transliterate("nanana") == "ななな"
    assert english.transliterate("remember") == "れめんばー"
    assert english.transliterate("star") == "すたー"
    assert english.transliterate("friends") == "ふれんず"


def test_reading_prefers_the_dictionary_and_tries_the_apostrophe_form_first(monkeypatch):
    asked = []

    def lookup(word):
        asked.append(word)
        return {"dont": "ドント"}.get(word)

    monkeypatch.setattr(english, "dictionary", lookup)
    assert english.reading("Don't") == "ドント"
    assert asked == ["don't", "dont"]


def test_reading_falls_back_to_sound_rules(no_dictionary):
    assert english.reading("Lalala") == "ラララ"
    assert english.reading("Gott") == "ゴト"


def test_initialisms_are_spelled_out(no_dictionary):
    assert english.reading("ICBM") == "アイシービーエム"
    assert english.reading("tv") == "ティーブイ"
    assert english.reading("NA") == "ナ"
    assert english.reading("NANANA") == "ナナナ"


def test_rewrite_keeps_known_words_and_japanese(no_dictionary):
    known = {"love", "you"}.__contains__
    assert english.rewrite("I love you ずっと", known) == "アイ love you ずっと"
    assert english.rewrite("Ｎａ-ｎａ 夜", known) == "ナ-ナ 夜"
    assert english.rewrite("朝を待つ", known) == "朝を待つ"


def test_sung_kana_reads_english_the_way_it_is_sung(no_dictionary):
    pytest.importorskip("pyopenjtalk")
    from vocalrc import g2p

    assert g2p.sung_kana("Na-na-na") == "ななな"
    assert g2p.sung_kana("天気予報 ICBM") == g2p.kana("天気予報 ICBM")
    assert g2p.sung_kana("朝を待つ") == g2p.kana("朝を待つ")


def test_curly_apostrophes_do_not_split_contractions(monkeypatch):
    monkeypatch.setattr(english, "dictionary", {"don't": "ドント"}.get)
    assert english.rewrite("Don’t stop", {"stop"}.__contains__) == "ドント stop"


def test_y_counts_as_a_vowel_and_interjections_are_sounded(no_dictionary):
    assert english.reading("sky") == "スキー"
    assert english.reading("hmm") == "ンー"
    assert english.reading("U") == "ユー"


def test_a_word_the_rules_cannot_read_is_spelled_and_a_huge_token_is_left_alone(no_dictionary):
    assert english.reading("qe") == "キューイー"
    assert english.rewrite("w" * 65, lambda word: False) == "w" * 65


def test_known_word_separates_real_readings_from_letter_names():
    pytest.importorskip("pyopenjtalk")
    from vocalrc import g2p

    assert g2p.known_word("love")
    assert not g2p.known_word("remember")
    assert not g2p.known_word("na")
    assert g2p.kana("remember") == "あーるいーえむいーえむびーいーあーる"


def test_the_aligner_reads_lines_the_way_they_are_sung(no_dictionary):
    pytest.importorskip("pyopenjtalk")
    from vocalrc.aligner import line_kana

    assert line_kana("Na-na-na 夜") == "なななよる"
