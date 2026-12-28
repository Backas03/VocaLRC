import pytest

from vocalrc import english, g2p, phones

LEX = {
    "love": ["L", "AH1", "V"], "wins": ["W", "IH1", "N", "Z"], "all": ["AO1", "L"], "cat": ["K", "AE1", "T"], "bird": ["B", "ER1", "D"],
    "the": ["DH", "AH0"], "boy": ["B", "OY1"], "now": ["N", "AW1"], "day": ["D", "EY1"], "go": ["G", "OW1"], "my": ["M", "AY1"],
    "think": ["TH", "IH1", "NG", "K"], "rolling": ["R", "OW1", "L", "IH0", "NG"], "don't": ["D", "OW1", "N", "T"], "i'm": ["AY1", "M"],
    "x-ray": ["EH1", "K", "S", "R", "EY2"], "twenty": ["T", "W", "EH1", "N", "T", "IY0"], "one": ["W", "AH1", "N"],
    "measure": ["M", "EH1", "ZH", "ER0"], "judge": ["JH", "AH1", "JH"], "church": ["CH", "ER1", "CH"], "two": ["T", "UW1"],
}
PROBE = [
    "あいうえお", "かきくけこ", "がぎぐげご", "さしすせそ", "ざじずぜぞ", "たちつてと", "だぢづでど", "なにぬねの", "はひふへほ", "ばびぶべぼ",
    "ぱぴぷぺぽ", "まみむめも", "やゆよ", "らりるれろ", "わをん", "きゃきゅきょ", "ぎゃぎゅぎょ", "しゃしゅしょ", "じゃじゅじょ", "ちゃちゅちょ",
    "にゃにゅにょ", "ひゃひゅひょ", "びゃびゅびょ", "ぴゃぴゅぴょ", "みゃみゅみょ", "りゃりゅりょ", "ヴァヴィヴヴェヴォ", "ファフィフェフォ", "フュージョン",
    "ティディトゥドゥ", "テュデュ", "ツァツィツェツォ", "ウィウェウォ", "イェ", "シェジェチェ", "クァクォグァ", "キェギェ", "ニェヒェミェリェ",
    "スィズィ", "がっこう", "きって", "コンピューター", "ジュース", "ディズニー", "ずっと", "おねえさん", "東京", "今日はいい天気", "123",
    "ウォーター", "クィーン", "グィ", "すき焼き", "学生です", "キャッチしちゃった", "愛してる", "吸った", "ゔ", "ヷヸヹヺ", "ヶ月", "時々", "〆切",
    "あぁ", "ゎ", "君の名前を呼んだ", "朝を待つ", "千本桜", "1st", "ABC", "ﾊﾟﾋﾟﾌﾟ", "ンー", "ヴュ",
]


def test_inventory_is_sorted_unique_and_shared():
    symbols = phones.inventory()
    assert symbols == sorted(set(phones.INVENTORY))
    assert len(symbols) == len(phones.INVENTORY)
    assert all(len(symbol) == 1 for symbol in symbols)
    for table in (phones.JA, phones.ARPABET):
        assert set("".join(table.values())) <= phones.SYMBOLS
    assert set("".join(phones.KO_LEADS + phones.KO_VOWELS + phones.KO_CODAS)) <= phones.SYMBOLS


def test_every_token_pyopenjtalk_emits_is_mapped():
    seen = {token for text in PROBE for token in g2p.openjtalk().g2p(text).split()}
    unknown = sorted(seen - set(phones.JA) - g2p.SILENT)
    assert not unknown, f"unmapped pyopenjtalk tokens: {unknown}"
    assert {"ky", "sh", "ch", "ts", "j", "f", "N", "cl", "v", "I", "U"} <= seen


def test_arpabet_covers_all_39_phones_with_dedicated_english_symbols():
    assert len(phones.ARPABET) == 39
    assert phones.arpabet(["R"]) != phones.JA["r"]
    for name in ("AH", "AE", "ER", "TH", "DH", "NG", "ZH", "L", "R"):
        assert len(phones.ARPABET[name]) == 1
    assert len({phones.ARPABET[name] for name in ("AH", "AE", "ER", "TH", "DH", "NG", "ZH", "L", "R")}) == 9
    assert phones.arpabet(["CH"]) == phones.JA["ch"]
    assert phones.arpabet(["JH"]) == phones.JA["j"]


def test_japanese_plain_long_sokuon_nasal_palatal_devoiced():
    assert phones.ja("かきくけこ") == "kakikukeko"
    assert phones.ja("ケーキ") == "keeki"
    assert phones.ja("きって") == "kiʔte"
    assert phones.ja("ほん") == "hoɴ"
    assert phones.ja("きょう") == "kjoo"
    assert phones.ja("りゃ") == "ɾja"
    assert phones.ja("です") == "desu"
    assert phones.ja("ちつじ") == "tʃitsudʒi"
    assert phones.ja("君の名前を呼んだ") == "kiminonamaeojoɴda"


def test_latin_words_in_japanese_lines_always_take_the_katakana_route():
    assert phones.ja("loveの歌", LEX) == phones.en("love", {}) + phones.ja("の歌")
    assert phones.ja("loveの歌", LEX) != "ləv" + phones.ja("の歌")
    assert phones.phones("love", "ja", LEX) == phones.en("love", {})
    assert phones.phones("love", "en", LEX) == "ləv"
    assert phones.phones("love", "ko", LEX) == "ləv"
    assert phones.ja("BTSの歌", {}) == "biitiiesu" + phones.ja("の歌")


def test_language_is_required():
    with pytest.raises(ValueError):
        phones.phones("love", None)


def test_song_language_inference():
    assert phones.infer(["君の名前を", "love"]) == "ja"
    assert phones.infer(["東京", "love"]) == "ja"
    assert phones.infer(["사랑해", "love"]) == "ko"
    assert phones.infer(["사랑해", "東京"]) == "ko"
    assert phones.infer(["사랑해", "キミ"]) == "ja"
    assert phones.infer(["love wins all", "123"]) == "en"
    assert phones.infer(["ｷﾐ"]) == "ja"


def test_song_language_survives_jamo_block_marks_that_are_not_letters():
    assert phones.infer(["㄰"]) == "ko"
    assert phones.infer(["㆏", "㄰ 1"]) == "ko"


def test_song_language_ignores_stray_marks_and_counts_lines():
    assert phones.infer(["Hello・world"]) == "en"
    assert phones.infer(["Yeah ー"]) == "en"
    assert phones.infer(["Love ｰ"]) == "en"
    assert phones.infer(["Yeah ゛゜ ﾞ"]) == "en"
    assert phones.infer(["사랑해ー"]) == "ko"
    assert phones.infer(["I walk alone tonight"] * 19 + ["君の名前を呼んだ"]) == "en"
    assert phones.infer(["사랑해 너를"] * 28 + ["君の名前", "朝を待つ"]) == "ko"
    assert phones.infer(["love me baby"] * 7 + ["君の名前を", "朝を待つ", "あの日"]) == "ja"
    assert phones.infer(["東京", "千本桜"]) == "ja"


def test_korean_plain_syllables_and_vowels():
    assert phones.ko("가나다") == "kanata"
    assert phones.ko("어으") == "ʌɯ"
    assert phones.ko("와요") == "wajo"
    assert phones.ko("의자") == "ɯitʃa"


def test_korean_liaison_moves_the_tail_consonant():
    assert phones.ko("옷이") == "osi"
    assert phones.ko("국어") == "kukʌ"
    assert phones.ko("날이") == "naɾi"
    assert phones.ko("강아지") == "kaŋatʃi"


def test_korean_double_tails():
    assert phones.ko("읽어") == "ilkʌ"
    assert phones.ko("읽다") == "ikta"
    assert phones.ko("앉아") == "antʃa"
    assert phones.ko("없어") == "ʌpsʌ"


def test_korean_nasal_assimilation():
    assert phones.ko("국물") == "kuŋmul"
    assert phones.ko("닫는") == "tannɯn"
    assert phones.ko("밥만") == "pamman"


def test_korean_representative_tails_and_simple_hieuh():
    assert phones.ko("옷") == "ot"
    assert phones.ko("부엌") == "puʌk"
    assert phones.ko("잎") == "ip"
    assert phones.ko("낮") == "nat"
    assert phones.ko("밖") == "pak"
    assert phones.ko("좋아") == "tʃoa"
    assert phones.ko("축하") == "tʃuka"
    assert phones.ko("설날") == "sʌllal"


def test_korean_palatalisation():
    assert phones.ko("같이") == "katʃi"
    assert phones.ko("굳이") == "kutʃi"
    assert phones.ko("붙여") == "putʃʌ"
    assert phones.ko("닫히다") == "tatʃita"
    assert phones.ko("밭에") == "pate"


def test_korean_aspiration_of_cieuc_tails_and_glide_after_affricates():
    assert phones.ko("잊혀져") == "itʃʌtʃʌ"
    assert phones.ko("맞히다") == "matʃita"
    assert phones.ko("꽂혀") == "kotʃʌ"
    assert phones.ko("얹히다") == "ʌntʃita"
    assert phones.ko("져") == "tʃʌ"
    assert phones.ko("쳐") == "tʃʌ"
    assert phones.ko("쪄") == "tʃʌ"
    assert phones.ko("져요") == "tʃʌjo"


def test_korean_lateralisation_and_rieul_nasalisation():
    assert phones.ko("신라") == "silla"
    assert phones.ko("연락") == "jʌllak"
    assert phones.ko("원래") == "wʌlle"
    assert phones.ko("심리") == "simni"
    assert phones.ko("종로") == "tʃoŋno"
    assert phones.ko("국력") == "kuŋnjʌk"


def test_korean_digits_use_sino_korean_numbers():
    assert [phones.sino_korean(digits) for digits in ("0", "1", "10", "11", "20", "99", "100", "1000", "2024", "9999")] == ["영", "일", "십", "십일", "이십", "구십구", "백", "천", "이천이십사", "구천구백구십구"]
    assert phones.sino_korean("12345") == "일이삼사오"
    assert phones.sino_korean("07") == "영칠"
    assert phones.phones("2시에", "ko") == phones.ko("이") + phones.ko("시에")
    assert phones.phones("10", "ko") == phones.ko("십")
    assert phones.phones("10", "ja") == phones.japanese("10")
    assert phones.phones("10", "en", LEX) == phones.en("one zero", LEX)


def test_korean_routes_other_scripts():
    assert phones.ko("사랑해 love", LEX) == phones.ko("사랑해") + "ləv"
    assert phones.ko("사랑해 東京") == phones.ko("사랑해") + phones.ja("東京")


def test_english_monophthongs_and_diphthongs():
    assert phones.en("cat", LEX) == "kæt"
    assert phones.en("bird", LEX) == "bɚd"
    assert phones.en("the", LEX) == "ðə"
    assert phones.en("boy now day go my", LEX) == "boi" + "nau" + "dei" + "gou" + "mai"


def test_english_consonants():
    assert phones.en("think", LEX) == "θiŋk"
    assert phones.en("rolling", LEX) == "ɹouliŋ"
    assert phones.en("all", LEX) == "ol"
    assert phones.en("measure", LEX) == "meʒɚ"
    assert phones.en("judge church", LEX) == "dʒədʒ" + "tʃɚtʃ"


def test_english_apostrophes_and_hyphens():
    assert phones.en("don't", LEX) == "dount"
    assert phones.en("don’t", LEX) == "dount"
    assert phones.en("I'm", LEX) == "aim"
    assert phones.en("rollin'", LEX) == phones.en("rolling", LEX)
    assert phones.en("X-ray", LEX) == "eksɹei"
    assert phones.en("twenty-one", LEX) == phones.en("twenty one", LEX)


def test_english_out_of_lexicon_falls_back_to_kana_reading():
    assert phones.en("hello", {}) == phones.japanese(english.reading("hello"))
    assert phones.en("hello", {})
    assert phones.en("I'm", {}) == phones.japanese(english.reading("I'm"))
    assert phones.en("cat hello", LEX) == "kæt" + phones.japanese(english.reading("hello"))


def test_english_initialism_is_spelled():
    assert phones.en("BTS", {}) == phones.japanese(english.spelled("bts")) == "biitiiesu"
    assert phones.en("BTS", LEX) == "biitiiesu"


def test_lexicons_are_explicit_and_cmudict_never_falls_back(monkeypatch, tmp_path):
    phones.cmudict_lexicon.cache_clear()
    assert phones.load_lexicon("kana") == {}
    file = tmp_path / "cmudict.dict"
    monkeypatch.setattr(phones, "CMUDICT", file)
    with pytest.raises(RuntimeError, match="--lexicon kana"):
        phones.load_lexicon("cmudict")
    file.write_text("cat K AE1 T # animal\ncat(2) K AA1 T\n", encoding="utf-8")
    assert phones.load_lexicon("cmudict") == {"cat": ["K", "AE1", "T"]}
    assert phones.phones("cat", "en", phones.load_lexicon("cmudict")) == "kæt"
    assert phones.en("cat") == phones.en("cat", {})
    with pytest.raises(ValueError):
        phones.load_lexicon("ipa")
    phones.cmudict_lexicon.cache_clear()


def test_mixed_script_lines_route_each_run():
    assert phones.phones("Love wins all 사랑해", "ko", LEX) == "ləv" + "winz" + "ol" + phones.ko("사랑해")
    assert phones.phones("君の名前を呼んだ", "ja") == phones.ja("君の名前を呼んだ")
    assert phones.phones("、。!? ... 「」 ~", "ja") == ""
    assert phones.phones("2", "en", LEX) == "tu"
    assert phones.phones("2", "ja") == phones.japanese("2")
    assert phones.phones("ｷﾐ", "ja") == phones.phones("キミ", "ja")


@pytest.mark.parametrize("line", ["君の名前を呼んだ", "キャッチしちゃった", "봄날이 올까 국물", "읽어 봐 옷이", "I'm rolling down the hill, yeah", "Love wins all 사랑해", "BTS", "don't stop thinking", "1人で2025年 Café ß"])
def test_output_only_uses_inventory_symbols(line):
    for lexicon in ({}, LEX):
        out = phones.phones(line, phones.infer([line]), lexicon)
        assert out
        assert set(out) <= phones.SYMBOLS
