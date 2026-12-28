import json
import shutil
import unicodedata

import numpy as np
import pytest
import torch

from test_sidecar import post, serve, tone_wav, wav_bytes, heads
from vocalrc import lrc, words
from vocalrc.aligner import line_spans, line_target, load_aligner, share_encoder
from vocalrc.sidecar import ModelBackend, Service, StubBackend
from vocalrc.voice import Voice, VoiceHead


def lettered(text, kind="kana", language=None):
    def encode(piece):
        return line_target(piece, kind, language, "kana")

    target = encode(text)
    pieces, owner = words.assign(text, target, encode, str if kind == "phone" else None)
    flat = [letter for word in pieces for letter in word]
    assert "".join(flat) == text and all(pieces)
    assert owner == sorted(owner) and set(owner) == set(range(len(flat)))
    sounds = iter(["".join(token for token, index in zip(target, owner) if index == place) for place in range(len(flat))])
    return [[(letter, next(sounds)) for letter in word] for word in pieces]


def spoken(text, kind="kana", language=None):
    found = lettered(text, kind, language)
    return ["".join(letter for letter, _ in word) for word in found], ["".join(sound for _, sound in word) for word in found]


def test_korean_words_keep_the_sounds_that_move_across_a_space():
    texts, sounds = spoken("옷 안에 꽃", "phone", "ko")
    assert texts == ["옷 ", "안에 ", "꽃"]
    assert sounds == ["ot", "ane", "kot"]
    assert spoken("LOVE는 (좋아)", "phone", "ko")[0] == ["LOVE는 ", "(좋아)"]


def test_japanese_lines_split_into_dictionary_words_with_their_original_spelling():
    pytest.importorskip("pyopenjtalk")
    texts, sounds = spoken("君の名前 Hello 3回だけ、「呼んだ」！")
    assert texts == ["君", "の", "名前 ", "Hello ", "3", "回", "だけ、", "「呼ん", "だ」！"]
    assert sounds[:4] == ["きみ", "の", "なまえ", "はろー"]
    assert spoken("ﾃｽﾄ２０２６年 １人で、10月10日")[0] == ["ﾃｽﾄ", "２０２６", "年 ", "１人", "で、", "10月", "10日"]


def test_a_word_takes_the_reading_it_has_inside_the_line():
    pytest.importorskip("pyopenjtalk")
    texts, sounds = spoken("海越しに踏み出さない")
    assert dict(zip(texts, sounds))["踏み出さ"] == "ふみださ"


def test_marks_without_a_sound_stay_with_a_neighbour():
    assert spoken("♪ love … wins (all) ♪", "phone", "en")[0] == ["♪ love … ", "wins ", "(all) ♪"]
    assert words.assign("…!?", [], lambda piece: []) == ([], [])
    assert words.join(["a", "「", "…", "b", "「"], {0, 3}) == ["a", "「…b「"]


def test_korean_words_split_into_syllables():
    assert lettered("안녕히가세요", "phone", "ko") == [[("안", "an"), ("녕", "njʌŋ"), ("히", "hi"), ("가", "ka"), ("세", "se"), ("요", "jo")]]
    assert "|".join(letter for letter, _ in lettered("LOVE는 (좋아)", "phone", "ko")[0]).endswith("|는 ")
    assert [letter for letter, _ in lettered("LOVE는 (좋아)", "phone", "ko")[1]] == ["(좋", "아)"]


def test_japanese_words_split_into_letters_that_have_their_own_sound():
    pytest.importorskip("pyopenjtalk")
    assert lettered("溶けて")[0][:2] == [("溶", "と"), ("け", "け")]
    assert lettered("名前")[0] == [("名", "な"), ("前", "まえ")]
    assert lettered("今日")[0][0][0] in ("今", "今日")
    assert [letter for letter, _ in lettered("きゃっと")[0]] == ["きゃ", "っ", "と"]


def pronounced(text, sounds):
    pieces, owner = words.assign(text, list(sounds), lambda piece: list(sounds) if piece.strip() == text else [], str)
    assert owner == sorted(owner) and set(owner) == set(range(len(pieces[0])))
    return "|".join(pieces[0])


@pytest.mark.parametrize(
    "text, sounds, letters",
    [
        ("baby", "beibi", "b|a|b|y"),
        ("alone", "əloun", "a|l|o|ne"),
        ("higher", "haiɚ", "h|i|gh|er"),
        ("knife", "naif", "kn|i|fe"),
        ("through", "θɹu", "th|r|ough"),
        ("yesterday", "jestɚdei", "y|e|s|t|er|d|a|y"),
        ("just", "dʒəst", "j|u|s|t"),
        ("(we've", "wiv", "(w|e'|ve"),
        ("ＬＯＶＥ", "ləv", "Ｌ|Ｏ|ＶＥ"),
        ("cafe\u0301s", "kəfeiz", "c|a|f|e\u0301|s"),
    ],
)
def test_latin_words_split_where_their_spelling_has_a_sound(text, sounds, letters):
    assert pronounced(text, sounds) == letters


def test_laughter_takes_no_sound_from_a_latin_word():
    assert lettered("OK ㅋㅋㅋ", "phone", "ko")[0][-1][0].endswith("ㅋㅋㅋ")


def test_the_aligner_reads_its_own_sound_table(heads):
    text = "baby alone higher through"
    line = load_aligner(heads[2], align_only=True, batch_size=1).align_lines(np.zeros(16000 * 3, dtype=np.float32), [text], language="en", words=True)[0]
    assert [[letter["text"] for letter in word["letters"]] for word in line["words"]] == [[letter for letter, _ in word] for word in lettered(text, "phone", "en")]


def test_latin_in_a_japanese_line_stays_whole():
    pytest.importorskip("pyopenjtalk")
    assert ["Hello "] in [[letter for letter, _ in word] for word in lettered("君の名前 Hello 3回だけ")]


def test_loose_hangul_keeps_its_syllables():
    loose = unicodedata.normalize("NFD", "안녕")
    assert words.LETTER.findall(loose) == [unicodedata.normalize("NFD", ch) for ch in "안녕"]


def test_a_combining_voice_mark_is_not_cut_from_its_letter():
    pytest.importorskip("pyopenjtalk")
    assert all(not letter.startswith("\u3099") for word in lettered("か\u3099んばれ") for letter, _ in word)


def test_a_missing_dictionary_keeps_a_japanese_run_whole(monkeypatch):
    def missing():
        raise ImportError

    monkeypatch.setattr(words.g2p, "openjtalk", missing)
    assert words.split("君の名前 Hello") == ["君の名前 ", "Hello"]


def spiked(frames, spikes, size=6):
    log_probs = torch.full((frames, size), 0.001)
    log_probs[:, 0] = 1.0
    for frame, token in spikes:
        log_probs[frame] = 0.001
        log_probs[frame, token] = 1.0
    return (log_probs / log_probs.sum(-1, keepdim=True)).log()


def test_word_times_follow_the_tokens_and_leave_the_line_untouched():
    log_probs = spiked(300, [(50, 1), (60, 2), (100, 3), (105, 4), (200, 5)])
    targets = [[1, 2, 3, 4], [5]]
    parts = [([["one "], ["two"]], [0, 0, 1, 1]), ([["three"]], [0])]
    plain = line_spans(log_probs, targets)
    timed = line_spans(log_probs, targets, parts=parts)
    assert [{key: value for key, value in line.items() if key != "words"} for line in timed] == plain
    first, second = timed[0]["words"]
    assert (first["text"], second["text"]) == ("one ", "two")
    assert first["onset"] == timed[0]["onset"] == pytest.approx(1.0)
    assert first["end"] == pytest.approx(1.42)
    assert (second["onset"], second["end"]) == (pytest.approx(2.0), pytest.approx(2.32))
    shifted = line_spans(log_probs, targets, start=10.0, lag=0.5, parts=parts)[0]["words"]
    assert (shifted[1]["onset"], shifted[1]["end"]) == (pytest.approx(11.5), pytest.approx(11.82))


def test_a_word_never_runs_into_the_next_one():
    log_probs = spiked(100, [(50, 1), (52, 2)])
    first, second = line_spans(log_probs, [[1, 2]], parts=[([["a "], ["b"]], [0, 1])])[0]["words"]
    assert first["end"] == second["onset"] == pytest.approx(1.04)


def test_a_held_first_sound_keeps_a_word_at_its_start():
    log_probs = spiked(600, [(50, 1), (60, 2), (350, 3)])
    words_found = line_spans(log_probs, [[1, 2, 3]], parts=[([["a "], ["b"]], [0, 1, 1])])[0]["words"]
    assert words_found[1]["onset"] == pytest.approx(1.2)


def test_words_skipped_by_the_line_rule_share_the_time_up_to_the_next_word():
    log_probs = spiked(600, [(5, 1), (250, 2), (300, 3), (305, 4), (310, 5)])
    line = line_spans(log_probs, [[1, 2, 3, 4, 5]], parts=[([["a "], ["b "], ["c"]], [0, 1, 2, 2, 2])])[0]
    onsets = [word["onset"] for word in line["words"]]
    assert onsets[0] == line["onset"] and onsets == sorted(set(onsets))
    assert all(word["end"] > word["onset"] for word in line["words"])


def test_the_last_word_ends_before_the_next_line_starts():
    log_probs = spiked(200, [(50, 1), (54, 2)])
    first, second = line_spans(log_probs, [[1], [2]], parts=[([["a"]], [0]), ([["b"]], [0])])
    assert first["words"][-1]["end"] == second["onset"]


def test_letters_follow_the_voice_and_fill_their_word():
    log_probs = spiked(300, [(50, 1), (55, 2), (120, 3), (125, 4)])
    word, last = line_spans(log_probs, [[1, 2, 3, 4]], parts=[([["안", "녕", "히 "], ["가"]], [0, 1, 2, 3])])[0]["words"]
    assert [letter["text"] for letter in word["letters"]] == ["안", "녕", "히 "]
    assert [letter["onset"] for letter in word["letters"]] == pytest.approx([1.0, 1.1, 2.4])
    assert [letter["end"] for letter in word["letters"]] == pytest.approx([1.1, 2.4, 2.5])
    assert (word["text"], word["onset"], word["end"]) == ("안녕히 ", word["letters"][0]["onset"], word["letters"][-1]["end"])
    assert last["letters"] == [{key: last[key] for key in ("text", "onset", "end")}]


def test_a_letter_is_never_held_for_an_unlikely_time():
    log_probs = spiked(900, [(50, 1), (60, 2), (70, 3), (800, 4)])
    word = line_spans(log_probs, [[1, 2, 3, 4]], parts=[([["알", "기", "를"]], [0, 1, 2, 2])])[0]["words"][0]
    assert word["letters"][-1]["onset"] == pytest.approx(1.4)
    assert word["end"] == pytest.approx(5.4)


def test_a_word_ends_when_the_voice_does():
    log_probs = spiked(500, [(50, 1), (200, 2), (400, 3)])
    targets, parts = [[1, 2], [3]], [([["a "], ["b"]], [0, 1]), ([["c"]], [0])]
    sung = [50 <= frame < 100 or 200 <= frame < 330 or frame >= 400 for frame in range(500)]
    sung[80] = sung[81] = False
    plain = line_spans(log_probs, targets, parts=parts)
    heard = line_spans(log_probs, targets, parts=parts, voice=Voice(sung))
    assert [word["end"] for word in plain[0]["words"]] == pytest.approx([1.22, 4.22])
    assert [word["end"] for word in heard[0]["words"]] == pytest.approx([2.0, 6.6])
    assert heard[1]["words"][0]["end"] == pytest.approx(10.0)
    assert [[word["onset"] for word in line["words"]] for line in heard] == [[word["onset"] for word in line["words"]] for line in plain]
    assert [{key: line[key] for key in ("onset", "end", "confidence")} for line in heard] == [{key: line[key] for key in ("onset", "end", "confidence")} for line in plain]
    silent = line_spans(log_probs, targets, parts=parts, voice=Voice([False] * 500))
    assert silent == plain


def test_a_held_word_still_stops_at_the_next_one():
    log_probs = spiked(300, [(50, 1), (100, 2), (150, 3)])
    lines = line_spans(log_probs, [[1, 2], [3]], parts=[([["a "], ["b"]], [0, 1]), ([["c"]], [0])], voice=Voice([True] * 300))
    assert [word["end"] for word in lines[0]["words"]] == pytest.approx([2.0, 3.0])


def test_a_sound_found_long_after_the_voice_stopped_joins_the_letter_before():
    parts = [([["g", "i", "ve"]], [0, 1, 2])]
    log_probs = spiked(600, [(50, 1), (55, 2), (500, 3)])
    voice = Voice([True] * 90 + [False] * 400 + [True] * 110)
    word = line_spans(log_probs, [[1, 2, 3]], parts=parts, voice=voice)[0]["words"][0]
    assert [letter["text"] for letter in word["letters"]] == ["g", "ive"] and word["text"] == "give"
    assert word["end"] == word["letters"][-1]["end"] == pytest.approx(1.8)


def test_a_held_letter_keeps_the_sound_that_follows_it():
    parts = [([["g", "i", "ve"]], [0, 1, 2])]
    log_probs = spiked(600, [(50, 1), (55, 2), (230, 3)])
    for voice in (None, Voice([True] * 600), Voice([True] * 140 + [False] * 80 + [True] * 380), Voice([True] * 80 + [False] * 3 + [True] * 517)):
        assert len(line_spans(log_probs, [[1, 2, 3]], parts=parts, voice=voice)[0]["words"][0]["letters"]) == 3


def test_a_letter_whose_sounds_are_torn_apart_ends_with_the_voice():
    log_probs = spiked(600, [(50, 1), (55, 2), (500, 3), (505, 4)])
    voice = Voice([True] * 90 + [False] * 400 + [True] * 110)
    word = line_spans(log_probs, [[1, 2, 3, 4]], parts=[([["w", "i", "de"]], [0, 1, 1, 2])], voice=voice)[0]["words"][0]
    assert [letter["text"] for letter in word["letters"]] == ["w", "ide"] and word["end"] == pytest.approx(1.8)


def test_a_first_sound_far_ahead_of_its_letter_does_not_shorten_it():
    log_probs = spiked(600, [(5, 1), (400, 2), (405, 3), (410, 4), (415, 5)])
    voice = Voice([True] * 10 + [False] * 380 + [True] * 210)
    line = line_spans(log_probs, [[1, 2, 3, 4, 5]], parts=[([["I "], ["a", "m"]], [0, 0, 1, 2, 2])], voice=voice)[0]
    flat = [time for word in line["words"] for letter in word["letters"] for time in (letter["onset"], letter["end"])]
    assert flat == sorted(flat) and line["words"][0]["end"] > line["words"][0]["onset"] == line["onset"]


def test_a_line_of_one_letter_keeps_its_length_after_a_stray_first_sound():
    log_probs = spiked(900, [(50, 1), (500, 2), (505, 3), (510, 4)])
    voice = Voice([True] * 70 + [False] * 430 + [True] * 100 + [False] * 300)
    word = line_spans(log_probs, [[1, 2, 3, 4]], parts=[([["a"]], [0, 0, 0, 0])], voice=voice)[0]["words"][0]
    assert (word["onset"], word["end"]) == pytest.approx((9.9, 12.0))


def test_a_word_sung_after_a_rest_is_not_filled_before_it():
    parts = [([["I "], ["l", "o", "ve"]], [0, 1, 2, 3])]
    log_probs = spiked(600, [(50, 1), (55, 2), (500, 3), (510, 4)])
    voice = Voice([True] * 70 + [False] * 420 + [True] * 110)
    word = line_spans(log_probs, [[1, 2, 3, 4]], parts=parts, voice=voice)[0]["words"][1]
    assert [letter["text"] for letter in word["letters"]] == ["l", "o", "ve"]
    assert word["letters"][1]["onset"] == pytest.approx(10.0)


def test_the_voice_is_read_at_the_time_of_the_answer():
    voice = Voice([True] * 100 + [False] * 100, start=10.0)
    assert voice.held(10.5) == pytest.approx(12.0)
    assert voice.held(13.0) == 13.0 and voice.held(99.0) == 99.0


def test_a_rest_that_is_almost_over_still_counts():
    voice = Voice([True] * 52 + [False] * 9 + [True] * 100)
    assert [voice.held(frame * 0.02 + 0.001) for frame in (59, 60)] == pytest.approx([1.181, 1.201])
    assert voice.held(1.221) == pytest.approx(3.22)


def test_a_saved_voice_detector_changes_only_word_ends(heads, tmp_path):
    kana, phone, _ = heads
    shutil.copytree(kana, tmp_path / "ka")
    model = load_aligner(tmp_path / "ka", align_only=True, batch_size=1).model
    head = VoiceHead(model.whisper.config.d_model)
    torch.nn.init.zeros_(head.out.weight)
    torch.nn.init.ones_(head.out.bias)
    head.save(tmp_path / "ka")
    audio, lines = np.random.default_rng(0).normal(0, 0.1, 16000 * 6).astype("float32"), ["あいう", "かきく"]
    before = load_aligner(kana, align_only=True, batch_size=1)
    after = load_aligner(tmp_path / "ka", align_only=True, batch_size=1)
    assert before.voice is None and share_encoder(phone, after).voice is after.voice
    assert Service(ModelBackend(tmp_path / "ka", align_only=True)).health()["voice"] is True
    assert "voice" not in Service(ModelBackend(kana, align_only=True)).health()
    assert after.align_lines(audio, lines) == before.align_lines(audio, lines)
    first, second = after.align_lines(audio, lines, words=True)
    assert first["words"][-1]["end"] == pytest.approx(min(second["onset"], first["words"][-1]["letters"][-1]["onset"] + 4.0), abs=0.002)
    for other in (VoiceHead(model.whisper.config.d_model + 8), VoiceHead(model.whisper.config.d_model, base="other")):
        other.save(tmp_path / "ka")
        with pytest.raises(ValueError, match="another base encoder"):
            load_aligner(tmp_path / "ka", align_only=True)


def test_letters_stop_where_the_next_line_starts():
    log_probs = spiked(200, [(50, 1), (54, 2), (57, 3)])
    first, second = line_spans(log_probs, [[1, 2], [3]], lag=0.0, parts=[([["a", "b"]], [0, 1]), ([["c"]], [0])])
    assert first["words"][-1]["letters"][-1]["end"] == first["words"][-1]["end"] == second["onset"]


def test_a_variation_selector_stays_with_its_symbol():
    pytest.importorskip("pyopenjtalk")
    assert all(not text.startswith("\ufe0f") for text in spoken("夢\u2764\ufe0f2人で")[0])


def test_a_run_the_dictionary_refuses_stays_whole(monkeypatch):
    class Refusing:
        def run_frontend(self, text):
            raise RuntimeError("too long")

    monkeypatch.setattr(words.g2p, "openjtalk", Refusing)
    assert words.split("君の名前 Hello") == ["君の名前 ", "Hello"]


def test_the_service_adds_words_only_when_asked(heads, serve):
    kana, phone, _ = heads
    base = serve(ModelBackend(kana, align_only=True, batch_size=1, phone_path=phone))
    for lyrics, first in (("사랑해 우리\n\n…\n옷 안에", ["사랑해 ", "우리"]), ("あいう love\n…", None)):
        status, _, body = post(base, {"lyrics": lyrics}, wav_bytes())
        plain = json.loads(body)
        assert status == 200 and all("words" not in line for line in plain["lines"])
        assert json.loads(post(base, {"lyrics": lyrics, "words": "false"}, wav_bytes())[2]) == plain
        status, _, body = post(base, {"lyrics": lyrics, "words": "true"}, wav_bytes())
        timed = json.loads(body)
        assert status == 200
        for line in timed["lines"]:
            sung = line.pop("words")
            assert bool(sung) == (line["onset"] is not None)
            if sung:
                assert "".join(word["text"] for word in sung) == line["text"].strip()
                assert sung[0]["onset"] == line["onset"]
                assert all("".join(letter["text"] for letter in word["letters"]) == word["text"] for word in sung)
                times = [time for word in sung for letter in word["letters"] for time in (letter["onset"], letter["end"])]
                assert times == sorted(times)
                assert all((word["onset"], word["end"]) == (word["letters"][0]["onset"], word["letters"][-1]["end"]) for word in sung)
            if first and line["index"] == 0:
                assert [word["text"] for word in sung] == first
        assert timed == plain


def test_the_service_refuses_an_unclear_words_value(serve):
    base = serve(StubBackend())
    status, _, body = post(base, {"lyrics": "one", "words": "yes"}, tone_wav())
    assert status == 400 and json.loads(body)["error"]["message"] == "words must be true or false, not yes"


def test_the_service_writes_an_lrc_file(serve):
    base = serve(StubBackend())
    status, _, body = post(base, {"lyrics": "one\n\ntwo", "response_format": "lrc"}, tone_wav())
    assert status == 200 and body.decode() == "[00:00.00]one\n[00:01.00]two\n"
    status, _, body = post(base, {"lyrics": "one\n\ntwo", "response_format": "lrc", "words": "true"}, tone_wav())
    assert status == 200 and body.decode() == "[00:00.00]<00:00.00>one<00:01.00>\n[00:01.00]<00:01.00>two<00:02.00>\n"
    status, _, body = post(base, {"response_format": "lrc"}, tone_wav())
    assert status == 400 and json.loads(body)["error"]["message"] == "response_format lrc needs lyrics"


def test_a_written_lrc_reads_back_with_the_same_lines():
    lines = [
        {"text": " 君の 名前 ", "onset": 59.996, "words": [{"text": "君の ", "onset": 59.996, "end": 61.0}, {"text": "名前", "onset": 61.0, "end": 62.5}]},
        {"text": "lost", "onset": None},
        {"text": "far", "onset": 6123.456},
    ]
    text = lrc.render(lines)
    assert text == "[01:00.00]<01:00.00>君の <01:01.00>名前<01:02.50>\nlost\n[102:03.46]far\n"
    assert lrc.parse(text) == [lrc.Line(60.0, "君の 名前"), lrc.Line(6123.46, "far")]
