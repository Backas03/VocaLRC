# VocaLRC

**Easily create synced LRC files with VocaLRC. Supports Japanese, Korean, and English songs, with a special focus on Vocaloid tracks.**

[한국어](README.ko.md) · [日本語](README.ja.md) · [Model card](docs/model_card.md) · [Evaluation](docs/evaluation.md)

VocaLRC comes with two models: an **ALA** (automatic lyrics alignment) model that times lyrics to a song, and an **ASR** (automatic speech recognition) model that transcribes lyrics from audio.

The ALA model automatically detects both line-level and **word-level** lyric timestamps—no vocal separation or existing timestamps required.

## Demo

A web lyrics page showing the line, word and letter times found by VocaLRC. The alignment model was not trained on any of these songs.

<table>
<tr><td width="50%"><b>Vocaloid</b><br><video src="https://github.com/user-attachments/assets/ddf3c2c6-0701-438c-a4e1-85d4ea751e48" controls></video></td><td width="50%"><b>Japanese</b><br><video src="https://github.com/user-attachments/assets/1b93f56f-3b9c-4e07-a3ba-d1605291f4b6" controls></video></td></tr>
<tr><td width="50%"><b>Korean</b><br><video src="https://github.com/user-attachments/assets/612d8d39-fd79-4569-a1b1-0be9d69dd97e" controls></video></td><td width="50%"><b>English</b><br><video src="https://github.com/user-attachments/assets/66758234-da94-43e0-9f97-bb1530e2d47e" controls></video></td></tr>
</table>

Songs: [アンスロポフォビア feat. 初音ミク](https://www.youtube.com/watch?v=YyX9J1Azkx0) (リスミー, [CC BY 3.0](https://creativecommons.org/licenses/by/3.0/)), [可愛くてごめん feat. ちゅーたん（CV：早見沙織）](https://commons.wikimedia.org/wiki/File:%E5%8F%AF%E6%84%9B%E3%81%8F%E3%81%A6%E3%81%94%E3%82%81%E3%82%93_feat._%E3%81%A1%E3%82%85%E3%83%BC%E3%81%9F%E3%82%93%EF%BC%88CV%EF%BC%9A%E6%97%A9%E8%A6%8B%E6%B2%99%E7%B9%94%EF%BC%89%EF%BC%8FHoneyWorks.webm) (HoneyWorks, [CC BY 3.0](https://creativecommons.org/licenses/by/3.0/)), [아예 (Ah Yeah)](https://commons.wikimedia.org/wiki/File:%28EXID%28%EC%9D%B4%EC%97%91%EC%8A%A4%EC%95%84%EC%9D%B4%EB%94%94%29%29_%EC%95%84%EC%98%88_%28Ah_Yeah%29_Music_Video_%28Official_MV%29.webm) (EXID, [CC BY 3.0](https://creativecommons.org/licenses/by/3.0/)), [Is It Right?](https://www.jamendo.com/track/1559614/is-it-right) (Lower Loveday, [CC BY-SA 3.0](https://creativecommons.org/licenses/by-sa/3.0/)). The videos are excerpts with the lyrics display added, and each keeps the license of its song.

## Approach

```mermaid
flowchart LR
    A[Song] --> B["Whisper large-v3-turbo<br/>encoder (frozen)"]
    B --> C[Phone head<br/>Japanese, Korean, English]
    C --> E[Forced alignment]
    L[Lyrics] --> E
    E --> F[LRC]
```

A frozen Whisper encoder reads the song in 30-second windows. A small CTC head turns the encoder output into sound probabilities every 20 ms, while the lyrics are converted into the same phonetic units. Forced alignment then finds the optimal position for every line across the entire song at once.

## Setup

Python 3.11 or later is required.

```bash
pip install git+https://github.com/Backas03/VocaLRC
```

To use an NVIDIA GPU on Windows, please install the CUDA builds of [`torch` and `torchaudio`](https://pytorch.org/get-started/locally/) first; otherwise, the CPU builds will be installed automatically.

## Model

| Model | Task | Languages | Predicts | Size |
|---|---|---|---|---|
| [`vocalrc-align-v1`](https://huggingface.co/Backas03/vocalrc-align-v1) | ALA | Japanese, Korean, English | phones | 25 MB |
| [`vocalrc-transcribe-v1`](https://huggingface.co/Backas03/vocalrc-transcribe-v1) | ASR | Japanese (also usable for Korean and English) | lyrics text | 1.6 GB |

The encoder for `vocalrc-align-v1` is downloaded separately from Hugging Face (1.6 GB). On an RTX 5080, the model uses about 3 GB of VRAM and aligns a 4-minute song in roughly 1 second. On a CPU, the same song takes about 40 seconds.

## Command-Line Usage

```bash
vocalrc align song.mp3 lyrics.txt -o song.lrc
```

The song can be an MP3, WAV, FLAC, or OGG file, and `lyrics.txt` should hold one lyric line per row. The language is automatically detected from the lyrics unless specified via `--language`. Adding `--words` includes word-level timestamps, and `vocalrc align --help` lists all other options.

The model is downloaded on the first run and cached in `~/.cache/vocalrc` (`VOCALRC_HOME` changes this location); the encoder is stored in the Hugging Face cache (`HF_HOME` changes this location).

## Python Usage

```python
from vocalrc.aligner import load_aligner
from vocalrc.hub import model_path
from vocalrc.model import pick_device

aligner = load_aligner(model_path(), pick_device(), align_only=True)

lines = open("lyrics.txt", encoding="utf-8").read().splitlines()
for text, line in zip(lines, aligner.align_lines("song.wav", lines)):
    print(line["onset"], line["end"], line["confidence"], text)
```

`song.wav` must be sampled at 16 kHz. The language is detected from the lyrics unless you pass `language="ja"`, `"ko"`, or `"en"`. Times are returned in seconds, and `onset` is `None` for any line that could not be placed.

```python
# Word times (split on spaces; Japanese on dictionary words)
for line in aligner.align_lines("song.wav", lines, words=True):
    for word in line["words"]:
        # end is when the voice stops
        print(word["text"], word["onset"], word["end"])
        # Letter times (English is grouped by sound, as in h|i|gh|er)
        for letter in word["letters"]:
            print(letter["text"], letter["onset"], letter["end"])
```

`timing="voice"` gives the exact moment the voice starts; the default, `"lrc"`, is about 0.2 seconds earlier to match standard LRC conventions. `vocalrc.lrc.render` easily generates LRC text with word timestamps:

```python
from vocalrc.lrc import render

result = aligner.align_lines("song.wav", lines, timing="voice", words=True)
print(render([{"text": text, **line} for text, line in zip(lines, result)]))
```

## Accuracy (ALA)

### How Close the Lines Are

Share of lines that start within each allowed error, over all 145 test songs (6,298 lines) together. Higher is better.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/images/spread-en-dark.svg">
  <img src="docs/images/spread-en-light.svg" alt="Lyric timing by allowed error: share of lines for VocaLRC, MMS and Whisper large-v3-turbo">
</picture>

The chart compares the three models on each test set. A lower median error is better; for the other columns, higher is better.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/images/sets-en-dark.svg">
  <img src="docs/images/sets-en-light.svg" alt="Lyric timing on each test set for VocaLRC, MMS and Whisper large-v3-turbo: median error and share of lines within 0.1, 0.3 and 0.5 seconds">
</picture>

Because online LRC files are often timed to a different release of the song, the charts above remove one constant shift per song. Every set except Jamendo is scored against LRC files collected from the internet, which contain timing errors of their own. Because Whisper is not an alignment model, its predicted word timestamps were matched to the lyrics. Instructions for reproducing these scores can be found in [docs/evaluation.md](docs/evaluation.md).

<details>
<summary>More: large misses and results without offset correction</summary>

### Large Misses

Lines that are more than 1 second off or could not be placed at all. Lower is better.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/images/misses-en-dark.svg">
  <img src="docs/images/misses-en-light.svg" alt="Large misses: lines off by more than 1 second for VocaLRC, MMS and Whisper large-v3-turbo">
</picture>

### Without Per-Song Offset Correction

Below are the percentages of lines within 0.3 seconds when the constant shift of each song is kept:

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/images/unshifted-en-dark.svg">
  <img src="docs/images/unshifted-en-light.svg" alt="Lines within 0.3 seconds without offset correction for VocaLRC, MMS and Whisper large-v3-turbo">
</picture>

</details>

### Word Times

Start and end times of the 5,693 words in the 20 hand-timed Jamendo songs: share of words within each allowed error, measured with `timing="voice"`. Higher is better. Japanese and Korean word times have not been measured because no hand-timed reference data is available for them.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/images/words-en-dark.svg">
  <img src="docs/images/words-en-light.svg" alt="Share of Jamendo words whose start and end fall within each allowed error, with the median errors">
</picture>

## Lyrics Transcription (ASR, Experimental)

A separate model—Whisper large-v3 fine-tuned on Japanese Vocaloid songs—transcribes lyrics directly from audio alone. Its output still requires manual correction.

```bash
pip install "vocalrc[transcribe] @ git+https://github.com/Backas03/VocaLRC"

vocalrc transcribe song.mp3 -o lyrics.txt
vocalrc align song.mp3 lyrics.txt -o song.lrc
```

Correct `lyrics.txt` before aligning it. The language is detected from the song unless specified via `--language`. The model (`vocalrc-transcribe-v1`, 1.6 GB) is downloaded the first time you transcribe a song.

The chart shows accuracy, which is 100 minus the character error rate (CER); higher is better.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/images/transcription-en-dark.svg">
  <img src="docs/images/transcription-en-light.svg" alt="Lyrics transcription accuracy of VocaLRC, Whisper and Cohere Transcribe 2">
</picture>

This model was not trained on Korean or English, and its differences from Whisper large-v3 here are not statistically significant.

† Decoded with different tools than the other models, so differences of a few percentage points are not meaningful.

The released model is stored in `int8`: it uses 3.5 GB of VRAM and transcribes a 4-minute song in about 12 seconds on an RTX 5080. Without this compression, it would use 5.4 GB with nearly the same CER (34.8 % on the Vocaloid songs).

<details>
<summary>More: error rates by test set and VRAM use</summary>

For CER, lower is better. Kana CER compares phonetic readings, ignoring kanji and kana spelling differences. WER is not used because Japanese does not separate words with spaces.

### 29 Japanese Vocaloid Songs

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/images/cer-vocaloid-en-dark.svg">
  <img src="docs/images/cer-vocaloid-en-light.svg" alt="Character error rates of seven models on 29 Vocaloid songs">
</picture>

### 18 Japanese Songs by Human Singers

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/images/cer-japanese-en-dark.svg">
  <img src="docs/images/cer-japanese-en-light.svg" alt="Character error rates of VocaLRC and Whisper on 18 Japanese songs by human singers">
</picture>

### Korean and English Songs

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/images/cer-korean-english-en-dark.svg">
  <img src="docs/images/cer-korean-english-en-light.svg" alt="Character error rates of VocaLRC, Whisper and Cohere Transcribe 2 on Korean and English songs">
</picture>

### Size

Accuracy on the Vocaloid songs (100 minus CER) against VRAM use. Up is more accurate, and left is lighter.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/images/vram-en-dark.svg">
  <img src="docs/images/vram-en-light.svg" alt="Vocaloid transcription accuracy against VRAM for each model">
</picture>

</details>

## License

Code, `vocalrc-align-v1`: [MIT License](LICENSE) <br>
`vocalrc-transcribe-v1`: [Apache License 2.0](https://www.apache.org/licenses/LICENSE-2.0). <br>
`vocalrc/cmudict.dict`: (CMU Pronouncing Dictionary) [its own license](vocalrc/cmudict.LICENSE).
