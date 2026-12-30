# VocaLRC

**VocaLRCを使って、同期済みのLRCファイルを簡単に作成できます。日本語・韓国語・英語の楽曲に対応しており、特にVOCALOID楽曲に特化しています。**

[English](README.md) · [한국어](README.ko.md) · [Model card](docs/model_card.md) · [Evaluation](docs/evaluation.md)

VocaLRCは、楽曲に歌詞のタイミングを合わせる **ALA**（Automatic Lyrics Alignment、自動歌詞アライメント）モデルと、音源から歌詞を書き起こす **ASR**（Automatic Speech Recognition、自動音声認識）モデルを提供します。

ALAモデルは、歌詞の行単位と**単語単位のタイミング**をどちらも自動で検出します。ボーカル分離（オフボーカル化）や既存のタイムスタンプがなくても、そのままお使いいただけます。

## デモ

VocaLRCが検出した行・単語・文字のタイミングを、ウェブの歌詞ページに表示した動画です。4曲とも、アライメントモデルの学習には使用していません。

<table>
<tr><td width="50%"><b>VOCALOID</b><br><video src="https://github.com/user-attachments/assets/ddf3c2c6-0701-438c-a4e1-85d4ea751e48" controls></video></td><td width="50%"><b>日本語</b><br><video src="https://github.com/user-attachments/assets/1b93f56f-3b9c-4e07-a3ba-d1605291f4b6" controls></video></td></tr>
<tr><td width="50%"><b>韓国語</b><br><video src="https://github.com/user-attachments/assets/612d8d39-fd79-4569-a1b1-0be9d69dd97e" controls></video></td><td width="50%"><b>英語</b><br><video src="https://github.com/user-attachments/assets/66758234-da94-43e0-9f97-bb1530e2d47e" controls></video></td></tr>
</table>

使用楽曲: [アンスロポフォビア feat. 初音ミク](https://www.youtube.com/watch?v=YyX9J1Azkx0) (リスミー, [CC BY 3.0](https://creativecommons.org/licenses/by/3.0/)), [可愛くてごめん feat. ちゅーたん（CV：早見沙織）](https://commons.wikimedia.org/wiki/File:%E5%8F%AF%E6%84%9B%E3%81%8F%E3%81%A6%E3%81%94%E3%82%81%E3%82%93_feat._%E3%81%A1%E3%82%85%E3%83%BC%E3%81%9F%E3%82%93%EF%BC%88CV%EF%BC%9A%E6%97%A9%E8%A6%8B%E6%B2%99%E7%B9%94%EF%BC%89%EF%BC%8FHoneyWorks.webm) (HoneyWorks, [CC BY 3.0](https://creativecommons.org/licenses/by/3.0/)), [아예 (Ah Yeah)](https://commons.wikimedia.org/wiki/File:%28EXID%28%EC%9D%B4%EC%97%91%EC%8A%A4%EC%95%84%EC%9D%B4%EB%94%94%29%29_%EC%95%84%EC%98%88_%28Ah_Yeah%29_Music_Video_%28Official_MV%29.webm) (EXID, [CC BY 3.0](https://creativecommons.org/licenses/by/3.0/)), [Is It Right?](https://www.jamendo.com/track/1559614/is-it-right) (Lower Loveday, [CC BY-SA 3.0](https://creativecommons.org/licenses/by-sa/3.0/))。楽曲の一部に歌詞画面を加えた動画で、各動画には元の楽曲のライセンスがそのまま適用されます。

## 仕組み

```mermaid
flowchart LR
    A[楽曲] --> B["Whisper large-v3-turbo<br/>エンコーダ（重み固定）"]
    B --> C[音素ヘッド<br/>日本語・韓国語・英語]
    C --> E[強制アライメント]
    L[歌詞] --> E
    E --> F[LRC]
```

重みを固定（frozen）したWhisperエンコーダで楽曲を30秒単位のウィンドウで読み込みます。小規模なCTCヘッドがエンコーダ出力を20ミリ秒ごとの発音確率へと変換し、歌詞側も同じ音素単位に変換されます。その後、強制アライメント（Forced alignment）によって、曲全体を通して各行の最適なタイミングを一度に算出します。

## セットアップ

Python 3.11以降の環境が必要です。

```bash
pip install git+https://github.com/Backas03/VocaLRC
```

Windows環境でNVIDIA GPUを使用する場合は、上記コマンドを実行する前にCUDA対応版の [`torch` および `torchaudio`](https://pytorch.org/get-started/locally/) を先にインストールしてください。未インストールの場合はCPU版が自動的に導入されます。

## モデル

| モデル | 機能 | 対応言語 | 予測単位 | サイズ |
|---|---|---|---|---|
| [`vocalrc-align-v1`](https://huggingface.co/Backas03/vocalrc-align-v1) | ALA | 日本語・韓国語・英語 | 音素（Phones） | 25 MB |
| [`vocalrc-transcribe-v1`](https://huggingface.co/Backas03/vocalrc-transcribe-v1) | ASR | 日本語（韓国語・英語でも使用可能） | 歌詞テキスト | 1.6 GB |

`vocalrc-align-v1` のエンコーダ（1.6 GB）はHugging Faceから別途ダウンロードされます。RTX 5080環境では、VRAM消費量は約3 GBで、4分間の楽曲を約1秒でアライメントできます。CPU環境では同じ楽曲の処理に約40秒かかります。

## コマンドラインでの使い方

```bash
vocalrc align song.mp3 lyrics.txt -o song.lrc
```

音声ファイルはMP3、WAV、FLAC、OGG形式に対応しています。`lyrics.txt` には1行につき1フレーズの歌詞を記述してください。`--language` で言語を指定しない場合は、歌詞の内容から自動的に言語を判定します。`--words` を付けると単語単位のタイムスタンプも出力され、その他のオプションは `vocalrc align --help` で確認できます。

初回実行時にモデルが自動ダウンロードされ、`~/.cache/vocalrc` に保存されます（保存先は環境変数 `VOCALRC_HOME` で変更可能）。エンコーダはHugging Faceのキャッシュディレクトリ（`HF_HOME` で変更可能）に保存されます。

## Pythonでの使い方

```python
from vocalrc.aligner import load_aligner
from vocalrc.hub import model_path
from vocalrc.model import pick_device

aligner = load_aligner(model_path(), pick_device(), align_only=True)

lines = open("lyrics.txt", encoding="utf-8").read().splitlines()
for text, line in zip(lines, aligner.align_lines("song.wav", lines)):
    print(line["onset"], line["end"], line["confidence"], text)
```

`song.wav` は16 kHzのサンプリングレートである必要があります。`language="ja"`、`"ko"`、`"en"` を指定しない場合は、歌詞の内容から自動的に言語を判定します。時間はすべて秒単位で出力され、位置を特定できなかった行の `onset` は `None` になります。

```python
# 単語ごとの時刻（韓国語・英語はスペース、日本語は辞書で分割）
for line in aligner.align_lines("song.wav", lines, words=True):
    for word in line["words"]:
        # end は歌声が止まった瞬間
        print(word["text"], word["onset"], word["end"])
        # 文字ごとの時刻（英語は h|i|gh|er のように発音単位）
        for letter in word["letters"]:
            print(letter["text"], letter["onset"], letter["end"])
```

`timing="voice"` は実際に発声が始まる瞬間を返し、デフォルトの `"lrc"` は一般的なLRCファイルの仕様に合わせてそれより約0.2秒早いタイミングを返します。`vocalrc.lrc.render` を使うと、単語タイムスタンプ付きのLRCテキストを簡単に作成できます。

```python
from vocalrc.lrc import render

result = aligner.align_lines("song.wav", lines, timing="voice", words=True)
print(render([{"text": text, **line} for text, line in zip(lines, result)]))
```

## 精度評価（ALA）

### 誤差分布

テスト楽曲145曲（6,298行）をすべて合わせ、許容誤差以内に始まる歌詞行の割合を示しています。数値が高いほど高精度です。

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/images/spread-ja-dark.svg">
  <img src="docs/images/spread-ja-light.svg" alt="歌詞タイミング: 許容誤差ごとの一致率。VocaLRC、MMS、Whisper large-v3-turboの比較">
</picture>

下のグラフはテストセットごとに3つのモデルを比較した結果で、誤差の中央値は低いほど、ほかは高いほど高精度です。

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/images/sets-ja-dark.svg">
  <img src="docs/images/sets-ja-light.svg" alt="テストセット別の歌詞タイミング。VocaLRC、MMS、Whisper large-v3-turboの誤差の中央値と0.1秒・0.3秒・0.5秒以内の割合の比較">
</picture>

インターネット上のLRCファイルは異なる音源リリース（無音区間の違いなど）に合わせて作成されていることが多いため、上記のグラフでは1曲ごとに一定のタイムシフト（ズレ）を補正したうえで評価しています。Jamendo以外のデータセットはすべてインターネットから収集したLRCファイルを正解として採点しているため、正解データ側にもタイミング誤差が含まれています。また、Whisperはアライメント専用モデルではないため、Whisperが出力した単語タイムスタンプを歌詞に照合して評価しました。スコアの再現手順については [docs/evaluation.md](docs/evaluation.md) をご覧ください。

<details>
<summary>詳細: 大幅なズレの発生率と、オフセット補正なしの結果</summary>

### 大幅なズレの発生率（Large misses）

正解から1秒を超えてズレた行、または位置を特定できなかった行の割合です。数値が低いほど優秀です。

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/images/misses-ja-dark.svg">
  <img src="docs/images/misses-ja-light.svg" alt="大幅なズレ: 1秒を超えてズレた行の割合。VocaLRC、MMS、Whisper large-v3-turboの比較">
</picture>

### 曲ごとの定数オフセット補正を行わない場合

曲ごとのシフト補正を行わずに0.3秒以内の精度を計測した結果は以下の通りです。

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/images/unshifted-ja-dark.svg">
  <img src="docs/images/unshifted-ja-light.svg" alt="オフセット補正なしで誤差0.3秒以内の行。VocaLRC、MMS、Whisper large-v3-turboの比較">
</picture>

</details>

### 単語単位のタイミング精度

手動でタイミングが作成されたJamendoの20曲（計5,693単語）において、`timing="voice"` を指定し、単語の開始時刻と終了時刻が許容誤差以内に収まった割合を示しています。数値が高いほど高精度です。日本語および韓国語については手動で作成された単語単位の正解データが存在しないため、測定を行っていません。

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/images/words-ja-dark.svg">
  <img src="docs/images/words-ja-light.svg" alt="Jamendo楽曲で単語の開始と終了が許容誤差以内に収まった割合と誤差の中央値">
</picture>

## 歌詞の文字起こし（ASR、実験的機能）

日本語VOCALOID楽曲でファインチューニングした別モデルの Whisper large-v3 を用いて、音声のみから歌詞を書き起こす機能です。出力結果には手動での修正が必要です。

```bash
pip install "vocalrc[transcribe] @ git+https://github.com/Backas03/VocaLRC"

vocalrc transcribe song.mp3 -o lyrics.txt
vocalrc align song.mp3 lyrics.txt -o song.lrc
```

アライメントの前に `lyrics.txt` の誤りを修正してください。`--language` で言語を指定しない場合は、音源から自動的に言語を判定します。モデル（`vocalrc-transcribe-v1`、1.6 GB）は、初めて文字起こしを実行するときにダウンロードされます。

下のグラフは100からCER（Character Error Rate、文字誤り率）を引いた精度で、数値が高いほど高精度です。

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/images/transcription-ja-dark.svg">
  <img src="docs/images/transcription-ja-light.svg" alt="歌詞の文字起こし精度。VocaLRC、Whisper、Cohere Transcribe 2の比較">
</picture>

このモデルは韓国語や英語での学習を行っておらず、両言語におけるWhisper large-v3とのスコア差に統計的な有意性はありません。

† 他のモデルとは異なるデコードツールを使用して評価しているため、数ポイント程度の差には実質的な意味がありません。

公開しているモデルは `int8` に圧縮した版で、RTX 5080環境ではVRAMを3.5 GB使用し、4分間の楽曲を約12秒で文字起こしします。圧縮しない場合は5.4 GBを使用しますが、CERはほぼ同じです（VOCALOID楽曲で34.8 %）。

<details>
<summary>詳細: テストセット別の誤り率とVRAM使用量</summary>

CERは低いほど高精度です。Kana CERは読み仮名ベースで比較するため、漢字とかなの表記揺れを無視して評価します。日本語には単語間のスペースがないため、WER（単語誤り率）は使用していません。

### 日本語VOCALOID楽曲（29曲）

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/images/cer-vocaloid-ja-dark.svg">
  <img src="docs/images/cer-vocaloid-ja-light.svg" alt="VOCALOID楽曲29曲の文字起こし誤り率。7モデルの比較">
</picture>

### 日本語人間歌唱楽曲（18曲）

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/images/cer-japanese-ja-dark.svg">
  <img src="docs/images/cer-japanese-ja-light.svg" alt="日本語人間歌唱楽曲18曲の文字起こし誤り率。VocaLRCとWhisperの比較">
</picture>

### 韓国語および英語楽曲

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/images/cer-korean-english-ja-dark.svg">
  <img src="docs/images/cer-korean-english-ja-light.svg" alt="韓国語・英語楽曲の文字起こし誤り率。VocaLRC、Whisper、Cohere Transcribe 2の比較">
</picture>

### モデルサイズとVRAM消費量

VOCALOID楽曲での精度（100からCERを引いた値）とVRAM使用量です。上ほど高精度、左ほど軽量です。

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/images/vram-ja-dark.svg">
  <img src="docs/images/vram-ja-light.svg" alt="モデルごとのVOCALOID楽曲の文字起こし精度とVRAM">
</picture>

</details>

## ライセンス

コード、`vocalrc-align-v1`: [MIT License](LICENSE) <br>
`vocalrc-transcribe-v1`: [Apache License 2.0](https://www.apache.org/licenses/LICENSE-2.0) <br>
`vocalrc/cmudict.dict`: (CMU Pronouncing Dictionary) [独自のライセンス](vocalrc/cmudict.LICENSE)
