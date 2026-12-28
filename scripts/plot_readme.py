from html import escape
from pathlib import Path

OUT = Path(__file__).resolve().parent.parent / "docs" / "images"
FONT = "-apple-system,'Segoe UI','Malgun Gothic','Noto Sans KR',Helvetica,Arial,sans-serif"
FONT_JA = "-apple-system,'Segoe UI','Yu Gothic UI','Hiragino Sans','Noto Sans JP',Helvetica,Arial,sans-serif"
THEMES = {
    "light": {"ink": "#1f2328", "sub": "#59636e", "grid": "#e4e7eb", "bg": "#ffffff", "other": "#8c959f",
              "VocaLRC": "#257de0", "Whisper large-v3-turbo": "#e0601f", "Whisper large-v3": "#008f73",
              "Cohere Transcribe 2": "#b97f00", "MMS": "#d6568c", "end": "#5b8c00"},
    "dark": {"ink": "#f0f6fc", "sub": "#9198a1", "grid": "#30363d", "bg": "#0d1117", "other": "#6e7681",
             "VocaLRC": "#4a9df5", "Whisper large-v3-turbo": "#f0834a", "Whisper large-v3": "#1dbf9f",
             "Cohere Transcribe 2": "#dea01e", "MMS": "#ee7fac", "end": "#7fae2b"},
}
SHAPES = {"VocaLRC": ("circle", ""), "Whisper large-v3-turbo": ("square", "10 5"),
          "Whisper large-v3": ("triangle", "2 4"), "Cohere Transcribe 2": ("diamond", "10 4 2 4"),
          "MMS": ("triangle", "2 4")}
SIZES = [(20, 868), (29, 1329), (18, 831), (20, 754), (20, 690), (18, 947), (20, 879)]
SPREAD = {
    "VocaLRC": [4.9, 37.5, 57.8, 71.9, 79.8, 84.9, 88.2, 90.3, 91.9, 92.9, 93.7, 94.3, 94.8, 95.3, 95.7, 95.9, 96.2, 96.3, 96.5, 96.7, 96.9],
    "MMS": [3.8, 28.8, 45.4, 56.8, 64.1, 68.3, 71.5, 73.7, 75.5, 76.7, 77.8, 78.6, 79.4, 79.9, 80.4, 80.9, 81.5, 81.9, 82.2, 82.5, 82.8],
    "Whisper large-v3-turbo": [2.4, 14.2, 23.8, 32.5, 39.6, 45.7, 50.7, 55.3, 59.1, 62.0, 65.0, 67.2, 69.3, 70.8, 72.3, 73.2, 74.0, 75.2, 76.1, 76.7, 77.5],
}
MISSES = {
    "VocaLRC": [1.7, 2.6, 3.0, 2.0, 2.3, 5.0, 4.9],
    "MMS": [22.1, 19.8, 7.8, 9.4, 11.9, 20.1, 25.4],
    "Whisper large-v3-turbo": [19.8, 23.4, 12.0, 28.0, 26.8, 20.8, 27.3],
}
UNSHIFTED = {
    "VocaLRC": [93.1, 84.7, 46.0, 63.8, 41.7, 61.4, 45.7],
    "MMS": [75.8, 38.4, 50.4, 44.4, 35.5, 42.6, 37.7],
    "Whisper large-v3-turbo": [31.2, 52.4, 31.4, 32.6, 20.0, 34.4, 25.0],
}
SETS = {
    "VocaLRC": [(0.03, 88.9, 95.9, 97.1), (0.07, 65.5, 93.5, 96.0), (0.09, 55.7, 89.8, 94.3), (0.10, 52.5, 90.1, 96.8),
                (0.12, 44.9, 83.3, 90.7), (0.11, 47.1, 83.4, 90.8), (0.12, 43.8, 78.8, 89.0)],
    "MMS": [(0.05, 67.4, 74.5, 76.0), (0.11, 47.2, 73.1, 76.4), (0.10, 50.3, 83.3, 88.6), (0.12, 45.2, 77.9, 86.6),
            (0.15, 37.2, 70.1, 79.3), (0.16, 37.3, 65.6, 74.2), (0.22, 31.7, 56.9, 66.7)],
    "Whisper large-v3-turbo": [(0.23, 25.2, 54.3, 71.0), (0.18, 27.8, 55.2, 66.9), (0.17, 29.7, 65.5, 78.8), (0.33, 19.2, 42.0, 55.6),
                               (0.40, 17.0, 36.7, 51.6), (0.25, 24.6, 50.6, 66.8), (0.29, 19.6, 45.3, 59.6)],
}
WORD_MEDIANS = [0.028, 0.041]
WORDS = [
    [0.0, 19.7, 37.4, 52.2, 63.6, 71.3, 76.8, 81.2, 84.2, 86.7, 88.7, 90.3, 91.7, 92.7, 93.7, 94.2, 94.7, 95.4, 95.7, 95.9, 96.2, 96.5, 96.7, 96.8, 97.0, 97.1, 97.2, 97.3, 97.4, 97.5, 97.5, 97.5, 97.6, 97.6, 97.6, 97.7, 97.8, 97.8, 97.9, 97.9, 98.0, 98.0, 98.0, 98.1, 98.1, 98.1, 98.1, 98.1, 98.1, 98.2, 98.2],
    [0.0, 15.0, 28.6, 40.2, 49.3, 56.3, 61.8, 66.7, 70.3, 73.4, 76.4, 79.1, 81.5, 83.4, 85.1, 86.4, 87.6, 88.8, 89.7, 90.5, 91.5, 92.1, 92.6, 92.9, 93.2, 93.6, 93.9, 94.3, 94.6, 94.8, 95.0, 95.1, 95.3, 95.5, 95.6, 95.8, 95.9, 96.0, 96.1, 96.3, 96.3, 96.4, 96.4, 96.5, 96.6, 96.6, 96.7, 96.8, 96.9, 96.9, 96.9],
]
TRAINING = [("Japanese Vocaloid", 904, 34589, 33.4), ("Korean", 197, 8290, 8.4), ("English", 127, 6365, 5.8)]
TRANSCRIBE = {
    "VocaLRC": [64.5, 85.7, 83.3, 90.2],
    "Whisper large-v3": [56.0, 79.7, 82.0, 89.9],
    "Whisper large-v3-turbo": [49.9, 81.2, 79.3, 89.5],
    "Cohere Transcribe 2": [47.3, None, 82.9, 91.4],
}
ERRORS = {
    "vocaloid": [("VocaLRC", 35.5, 25.0), ("Whisper large-v3", 44.0, 33.7), ("Whisper large-v2 †", 45.8, 35.4), ("HeartTranscriptor †", 46.0, 36.2),
                 ("Whisper large-v3-turbo", 50.1, 38.6), ("Cohere Transcribe 2 †", 52.7, 41.5), ("Qwen3-ASR 1.7B †", 63.4, 52.3)],
    "japanese": [("VocaLRC", 14.3, 9.8), ("Whisper large-v3-turbo", 18.8, 14.3), ("Whisper large-v3", 20.3, 15.7)],
    "korean-english": [("VocaLRC", 16.7, 9.8), ("Cohere Transcribe 2 †", 17.1, 8.6), ("Whisper large-v3", 18.0, 10.1), ("Whisper large-v3-turbo", 20.7, 10.5)],
}
MEMORY = [("VocaLRC", "(int8)", 3.5, 64.5), ("Whisper large-v3", "(float16)", 5.4, 56.0),
          ("Whisper large-v3-turbo", "(float16)", 2.6, 49.9), ("Cohere Transcribe 2", "†", 5.9, 47.3)]
TEXT = {
    "en": {
        "names": ["Jamendo English songs", "Japanese Vocaloid songs", "Japanese songs by human singers", "Korean songs, first set", "Korean songs, second set",
                  "English songs, first set", "English songs, second set"],
        "size": ("{} songs · {:,} lines", "timed by hand · "),
        "sets": ("Lyric timing on each test set", ["Median error", "Within 0.1 s", "Within 0.3 s", "Within 0.5 s"]),
        "words": ("Word timing on the Jamendo songs", ["Word start", "Word end"]),
        "spread": ("Lyric timing by allowed error", "Allowed error (seconds)"),
        "misses": "Large misses: lines off by more than 1 second",
        "unshifted": "Lines within 0.3 seconds, without offset correction",
        "transcribe": ("Lyrics transcription accuracy",
                       ["Vocaloid", "Japanese", "Korean", "English"]),
        "vocaloid": ("Transcription errors on 29 Vocaloid songs", ["CER", "Kana CER"]),
        "japanese": ("Transcription errors on 18 Japanese songs", ["CER", "Kana CER"]),
        "korean-english": ("Transcription errors on Korean and English songs", ["20 Korean songs, CER", "18 English songs, CER"]),
        "memory": ("Vocaloid transcription accuracy and VRAM", "VRAM (GB)"),
    },
    "ko": {
        "names": ["Jamendo 영어 곡", "일본어 보컬로이드 곡", "일본어 일반 가수 곡", "한국어 곡 (1차 세트)", "한국어 곡 (2차 세트)", "영어 곡 (1차 세트)", "영어 곡 (2차 세트)"],
        "size": ("{}곡 · {:,}줄", "수동 싱크 · "),
        "sets": ("테스트 세트별 가사 타이밍", ["중앙값 오차", "0.1초 이내", "0.3초 이내", "0.5초 이내"]),
        "words": ("Jamendo 곡의 단어 단위 타이밍", ["단어 시작", "단어 종료"]),
        "spread": ("가사 타이밍: 허용 오차별로 맞은 줄", "허용 오차 (초)"),
        "misses": "큰 오차: 1초 넘게 벗어난 줄",
        "unshifted": "고정 편차 보정 없이 0.3초 안에 맞은 줄",
        "transcribe": ("가사 받아쓰기 정확도",
                       ["보컬로이드", "일본어", "한국어", "영어"]),
        "vocaloid": ("보컬로이드 29곡 받아쓰기 오류율", ["CER", "Kana CER"]),
        "japanese": ("일본어 일반 가수 18곡 받아쓰기 오류율", ["CER", "Kana CER"]),
        "korean-english": ("한국어·영어 곡 받아쓰기 오류율", ["한국어 20곡 CER", "영어 18곡 CER"]),
        "memory": ("보컬로이드 받아쓰기 정확도와 VRAM", "VRAM (GB)"),
    },
    "ja": {
        "names": ["Jamendo英語曲", "日本語VOCALOID楽曲", "日本語人間歌唱楽曲", "韓国語楽曲（第1セット）", "韓国語楽曲（第2セット）", "英語楽曲（第1セット）", "英語楽曲（第2セット）"],
        "size": ("{}曲・{:,}行", "手動タイミング・"),
        "sets": ("テストセット別の歌詞タイミング", ["誤差の中央値", "0.1秒以内", "0.3秒以内", "0.5秒以内"]),
        "words": ("Jamendo楽曲の単語単位のタイミング", ["単語の開始", "単語の終了"]),
        "spread": ("歌詞タイミング: 許容誤差ごとの一致率", "許容誤差 (秒)"),
        "misses": "大幅なズレ: 1秒を超えてズレた行",
        "unshifted": "オフセット補正なしで誤差0.3秒以内の行",
        "transcribe": ("歌詞の文字起こし精度",
                       ["VOCALOID", "日本語", "韓国語", "英語"]),
        "vocaloid": ("VOCALOID楽曲29曲の文字起こし誤り率", ["CER", "Kana CER"]),
        "japanese": ("日本語人間歌唱楽曲18曲の文字起こし誤り率", ["CER", "Kana CER"]),
        "korean-english": ("韓国語・英語楽曲の文字起こし誤り率", ["韓国語 20曲 CER", "英語 18曲 CER"]),
        "memory": ("VOCALOID楽曲の文字起こし精度とVRAM", "VRAM (GB)"),
    },
}
WIDTH, HEIGHT, LEFT, RIGHT, TOP, BOTTOM = 800, 420, 56, 776, 112, 364


def text(x, y, value, color, size=13, anchor="middle", weight=400, halo=""):
    return f'<text x="{x:.1f}" y="{y:.1f}" fill="{color}" font-size="{size}" text-anchor="{anchor}" font-weight="{weight}"{halo}>{escape(value)}</text>'


def marker(shape, x, y, r, color, ring):
    style = f'fill="{color}" stroke="{ring}" stroke-width="2"'
    if shape == "circle":
        return f'<circle cx="{x:.1f}" cy="{y:.1f}" r="{r}" {style}/>'
    if shape == "square":
        return f'<rect x="{x - r:.1f}" y="{y - r:.1f}" width="{2 * r}" height="{2 * r}" {style}/>'
    corners = [(0, -r - 1), (r + 1, r), (-r - 1, r)] if shape == "triangle" else [(0, -r - 1), (r + 1, 0), (0, r + 1), (-r - 1, 0)]
    return '<polygon points="' + " ".join(f"{x + a:.1f},{y + b:.1f}" for a, b in corners) + f'" {style}/>'


def heading(title, description, height=HEIGHT, crop=56):
    return [f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 {crop} {WIDTH} {height - crop}" width="{WIDTH}" height="{height - crop}" role="img" font-family="{FONT}">',
            f"<title>{escape(title)}</title><desc>{escape(description)}</desc>"]


def frame(title, theme, low, high, description, crop=56):
    parts = heading(title, description, crop=crop)
    for value in range(low, high + 1, 10):
        y = height_of(value, low, high)
        parts += [f'<line x1="{LEFT}" x2="{RIGHT}" y1="{y:.1f}" y2="{y:.1f}" stroke="{theme["grid"]}"/>',
                  text(LEFT - 10, y + 4, f"{value} %", theme["sub"], 12, "end")]
    return parts


def height_of(value, low, high):
    return BOTTOM - (value - low) / (high - low) * (BOTTOM - TOP)


def legend(series, theme, notes={}):
    parts = []
    cursor = 16
    for name in series:
        shape, dash = SHAPES[name]
        label = f"{name} {notes[name]}" if name in notes else name
        parts += [f'<line x1="{cursor}" x2="{cursor + 32}" y1="76" y2="76" stroke="{theme[name]}" stroke-width="{4 if name == "VocaLRC" else 2}" stroke-dasharray="{dash or "none"}"/>',
                  marker(shape, cursor + 16, 76, 5, theme[name], theme["bg"]),
                  text(cursor + 40, 80, label, theme["ink"], 13, "start", 600 if name == "VocaLRC" else 400)]
        cursor += 64 + round(len(label) * 7.4)
    return parts


def line_chart(series, copy, theme, low, high=100, notes={}):
    title, labels = copy
    description = "; ".join(f"{name}: " + ", ".join(f"{label.replace(chr(10), ' ')} {value}" for label, value in zip(labels, values) if value is not None)
                            for name, values in series.items())
    parts = frame(title, theme, low, high, description)
    step = (RIGHT - LEFT) / len(labels)
    xs = [LEFT + step * (i + 0.5) for i in range(len(labels))]
    parts += legend(series, theme, notes)
    for name in reversed(series):
        shape, dash = SHAPES[name]
        points = [None if v is None else (x, height_of(v, low, high)) for x, v in zip(xs, series[name])]
        width = 4 if name == "VocaLRC" else 2
        for a, b in zip(points, points[1:]):
            if a and b:
                parts.append(f'<line x1="{a[0]:.1f}" y1="{a[1]:.1f}" x2="{b[0]:.1f}" y2="{b[1]:.1f}" stroke="{theme[name]}" stroke-width="{width}" stroke-linecap="round" stroke-dasharray="{dash or "none"}"/>')
        parts += [marker(shape, x, y, 6 if name == "VocaLRC" else 5, theme[name], theme["bg"]) for x, y in filter(None, points)]
    for i, (x, label) in enumerate(zip(xs, labels)):
        best, leader = max((values[i], name) for name, values in series.items() if values[i] is not None)
        if leader != "VocaLRC":
            parts.append(text(x, height_of(best, low, high) - 30, f"{leader} {best:.1f}", theme[leader], 12))
        parts.append(text(x, height_of(best, low, high) - 13, f'{series["VocaLRC"][i]:.1f}', theme["VocaLRC"], 14, weight=600))
        parts += [text(x, BOTTOM + 24 + 16 * row, line, theme["ink"] if row == 0 else theme["sub"]) for row, line in enumerate(label.split("\n"))]
    return "\n".join(parts + ["</svg>\n"])


def spread_chart(copy, theme):
    title, axis = copy
    marked = (0.1, 0.3, 0.5, 1.0)
    at = lambda values, seconds: values[round(seconds * 20)]
    description = "; ".join(f"{name}: " + ", ".join(f"{seconds} s {at(values, seconds)} %" for seconds in marked) for name, values in SPREAD.items())
    parts = frame(title, theme, 0, 100, description) + legend(SPREAD, theme)
    place = lambda seconds: LEFT + seconds * (RIGHT - LEFT - 24)
    parts += [text(place(tick / 10), BOTTOM + 20, f"{tick / 10:.1f}", theme["sub"], 12) for tick in range(11)]
    parts.append(text((LEFT + RIGHT) / 2, BOTTOM + 42, axis, theme["sub"]))
    for name, values in reversed(SPREAD.items()):
        shape, dash = SHAPES[name]
        points = " ".join(f"{place(i / 20):.1f},{height_of(value, 0, 100):.1f}" for i, value in enumerate(values))
        leading = name == "VocaLRC"
        parts.append(f'<polyline points="{points}" fill="none" stroke="{theme[name]}" stroke-width="{4 if leading else 2}" stroke-linejoin="round" stroke-linecap="round" stroke-dasharray="{dash or "none"}"/>')
        for seconds in marked:
            x, y = place(seconds), height_of(at(values, seconds), 0, 100)
            beside = seconds == 0.1 and not leading
            shift, drop = (12, 5) if beside else (0, 21 if name == "Whisper large-v3-turbo" else -12)
            parts += [marker(shape, x, y, 6 if leading else 5, theme[name], theme["bg"]),
                      text(x + shift, y + drop, f"{at(values, seconds):.1f}", theme[name], 14 if leading else 12, "start" if beside else "middle", weight=600 if leading else 400,
                           halo=f' stroke="{theme["bg"]}" stroke-width="4" paint-order="stroke"')]
    return "\n".join(parts + ["</svg>\n"])


def words_chart(copy, theme):
    title, labels, middle, axis = copy
    low, looks = 50, [("VocaLRC", "circle", "", 4), ("end", "square", "10 5", 3)]
    marked = (10, 30, 50)
    description = "; ".join(f"{label}: {middle} {median:.2f} s, " + ", ".join(f"{i / 100} s {values[i]} %" for i in marked)
                            for label, median, values in zip(labels, WORD_MEDIANS, WORDS))
    parts = frame(title, theme, low, 100, description)
    place = lambda i: LEFT + i / 50 * (RIGHT - LEFT - 24)
    parts += [text(place(tick), BOTTOM + 20, f"{tick / 100:.1f}", theme["sub"], 12) for tick in range(0, 51, 10)]
    parts.append(text((LEFT + RIGHT) / 2, BOTTOM + 42, axis, theme["sub"]))
    cursor = 16
    for label, median, (color, shape, dash, width) in zip(labels, WORD_MEDIANS, looks):
        note = f"{label} ({middle.lower()} {median:.2f} s)"
        parts += [f'<line x1="{cursor}" x2="{cursor + 32}" y1="76" y2="76" stroke="{theme[color]}" stroke-width="{width}" stroke-dasharray="{dash or "none"}"/>',
                  marker(shape, cursor + 16, 76, 5, theme[color], theme["bg"]), text(cursor + 40, 80, note, theme["ink"], 13, "start")]
        cursor += 280
    for values, (color, shape, dash, width) in reversed(list(zip(WORDS, looks))):
        first = next(i for i, value in enumerate(values) if value >= low)
        entry = first - (values[first] - low) / (values[first] - values[first - 1])
        points = [(place(entry), BOTTOM)] + [(place(i), height_of(values[i], low, 100)) for i in range(first, len(values))]
        parts.append(f'<polyline points="{" ".join(f"{x:.1f},{y:.1f}" for x, y in points)}" fill="none" stroke="{theme[color]}" stroke-width="{width}" stroke-linejoin="round" stroke-linecap="round" stroke-dasharray="{dash or "none"}"/>')
    for values, drop, (color, shape, dash, width) in zip(WORDS, (-12, 23), looks):
        for i in marked:
            x, y = place(i), height_of(values[i], low, 100)
            beside = drop > 0 and i == marked[0]
            parts += [marker(shape, x, y, 4 if i == marked[-1] else 5, theme[color], theme["bg"]),
                      text(x + 9 if beside else x, y + (15 if beside else drop), f"{values[i]:.1f}", theme[color], 14, "start" if beside else "middle", 600, f' stroke="{theme["bg"]}" stroke-width="4" paint-order="stroke"')]
    return "\n".join(parts + ["</svg>\n"])


def bar(left, y, width, thick, color):
    return f'<path d="M{left:.1f} {y:.1f}h{width - 4:.1f}a4 4 0 0 1 4 4v{thick - 8}a4 4 0 0 1 -4 4h{4 - width:.1f}z" fill="{color}"/>'


def swatches(series, theme):
    parts = []
    cursor = 16
    for model in series:
        parts += [f'<rect x="{cursor}" y="69" width="13" height="13" rx="3" fill="{theme[model]}"/>', text(cursor + 20, 80, model, theme["ink"], 13, "start")]
        cursor += 48 + round(len(model) * 7.4)
    return parts


def group_chart(series, title, names, size, theme, scale=None, best=max):
    top, pitch, thick, left, length = 100, 62, 13, 238, 490
    bottom = top + pitch * len(names)
    description = "; ".join(f"{name}: " + ", ".join(f"{model} {values[i]} %" for model, values in series.items()) for i, name in enumerate(names))
    parts = heading(title, description, bottom + 8)
    parts += swatches(series, theme)
    scale = scale or max(map(max, series.values()))
    parts.append(f'<line x1="{left}" x2="{left}" y1="{top - 4}" y2="{bottom - 12}" stroke="{theme["grid"]}"/>')
    for i, name in enumerate(names):
        y = top + pitch * i
        label = (size[1] if i == 0 else "") + size[0].format(*SIZES[i])
        parts += [text(left - 12, y + 18, name, theme["ink"], 13, "end"), text(left - 12, y + 36, label, theme["sub"], 12, "end")]
        winner = best(values[i] for values in series.values())
        for j, (model, values) in enumerate(series.items()):
            width = values[i] / scale * length
            parts += [bar(left, y + 15 * j, width, thick, theme[model]),
                      text(left + width + 7, y + 15 * j + 11, f"{values[i]:.1f} %", theme["ink"], 12, "start", 700 if values[i] == winner else 400)]
    return "\n".join(parts + ["</svg>\n"])


def sets_chart(copy, names, theme):
    title, columns = copy
    top, pitch, thick, first = 126, 60, 13, 224
    step = (WIDTH - 12 - first) / len(columns)
    bottom = top + pitch * len(names)
    forms, scales, bests = ["{:.2f} s"] + ["{:.1f} %"] * 3, [0.4, 100, 100, 100], [min, max, max, max]
    description = "; ".join(f"{name}, {model}: " + ", ".join(f"{column} {form.format(value)}" for column, form, value in zip(columns, forms, values[i]))
                            for i, name in enumerate(names) for model, values in SETS.items())
    parts = heading(title, description, bottom + 4) + swatches(SETS, theme)
    parts += [text(first - 12, top + pitch * i + 26, name, theme["ink"], 13, "end") for i, name in enumerate(names)]
    for k, column in enumerate(columns):
        left = first + step * k
        parts += [text(left, 112, column, theme["ink"], 13, "start", 600),
                  f'<line x1="{left:.1f}" x2="{left:.1f}" y1="{top - 4}" y2="{bottom - 12}" stroke="{theme["grid"]}"/>']
        for i in range(len(names)):
            winner = bests[k](values[i][k] for values in SETS.values())
            for j, (model, values) in enumerate(SETS.items()):
                value, y = values[i][k], top + pitch * i + 15 * j
                width = value / scales[k] * (step - 60)
                parts += [bar(left, y, width, thick, theme[model]),
                          text(left + width + 6, y + 11, forms[k].format(value), theme["ink"], 12, "start", 700 if value == winner else 400)]
    return "\n".join(parts + ["</svg>\n"])


def panel_chart(rows, copy, theme, forms, scales, best=None):
    title, columns = copy
    top, pitch, thick, first = 98, 32, 18, 224
    step = (WIDTH - 16 - first) / len(columns)
    bottom = top + pitch * len(rows)
    description = "; ".join(f"{name}: " + ", ".join(f"{column} {form.format(value)}" for column, form, value in zip(columns, forms, values)) for name, *values in rows)
    parts = heading(title, description, bottom + 16)
    compared = rows[0][0] == "VocaLRC"
    for i, column in enumerate(columns):
        left = first + step * i
        winner = best(values[i] for _, *values in rows) if best else None
        parts += [text(left, 84, column, theme["ink"], 13, "start", 600),
                  f'<line x1="{left:.1f}" x2="{left:.1f}" y1="{top}" y2="{bottom}" stroke="{theme["grid"]}"/>']
        for j, (name, *values) in enumerate(rows):
            y = top + pitch * j + (pitch - thick) / 2
            width = values[i] / scales[i] * (step - 64)
            parts += [bar(left, y, width, thick, theme["other" if compared and name != "VocaLRC" else "VocaLRC"]),
                      text(left + width + 8, y + 14, forms[i].format(values[i]), theme["ink"], 13, "start", 700 if values[i] == winner else 400)]
            if i == 0:
                parts.append(text(left - 12, y + 14, name, theme["ink"], 13, "end", 600 if name == "VocaLRC" else 400))
    return "\n".join(parts + ["</svg>\n"])


def memory_chart(copy, theme, low=40, high=70):
    title, axis = copy
    description = "; ".join(f"{name} {note} {accuracy} %, {gigabytes} GB" for name, note, gigabytes, accuracy in MEMORY)
    parts = frame(title, theme, low, high, description, 92)
    place = lambda gigabytes: LEFT + gigabytes / 7 * (RIGHT - LEFT)
    parts += [text(place(g), BOTTOM + 20, str(g), theme["sub"], 12) for g in range(8)]
    parts.append(text((LEFT + RIGHT) / 2, BOTTOM + 42, axis, theme["sub"]))
    for name, note, gigabytes, accuracy in MEMORY:
        x, y = place(gigabytes), height_of(accuracy, low, high)
        label = f"{name} {note}".strip()
        parts += [marker(SHAPES[name][0], x, y, 8, theme[name], theme["bg"]),
                  text(x, y - 17, f"{label} · {accuracy:.1f} %", theme["ink"], 13, weight=600 if name == "VocaLRC" else 400,
                       halo=f' stroke="{theme["bg"]}" stroke-width="4" paint-order="stroke"')]
    return "\n".join(parts + ["</svg>\n"])


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    for mode, theme in THEMES.items():
        training = panel_chart(TRAINING, ("Training data of the alignment model", ["Songs", "Lines", "Hours"]), theme,
                               ["{:,}", "{:,}", "{:.1f}"], [904, 34589, 33.4])
        (OUT / f"training-en-{mode}.svg").write_text(training, encoding="utf-8", newline="\n")
        for language, copy in TEXT.items():
            names, size = copy["names"], copy["size"]
            charts = {"spread": spread_chart(copy["spread"], theme),
                      "sets": sets_chart(copy["sets"], names, theme),
                      "words": words_chart((*copy["words"], copy["sets"][1][0], copy["spread"][1]), theme),
                      "misses": group_chart(MISSES, copy["misses"], names, size, theme, best=min),
                      "unshifted": group_chart(UNSHIFTED, copy["unshifted"], names, size, theme, 100),
                      "transcription": line_chart(TRANSCRIBE, copy["transcribe"], theme, 40, notes={"Cohere Transcribe 2": "†"}),
                      "vram": memory_chart(copy["memory"], theme)}
            for name, rows in ERRORS.items():
                worst = max(value for _, *values in rows for value in values)
                charts[f"cer-{name}"] = panel_chart(rows, copy[name], theme, ["{:.1f} %"] * 2, [worst] * 2, min)
            for name, svg in charts.items():
                (OUT / f"{name}-{language}-{mode}.svg").write_text(svg.replace(FONT, FONT_JA) if language == "ja" else svg, encoding="utf-8", newline="\n")


if __name__ == "__main__":
    main()
