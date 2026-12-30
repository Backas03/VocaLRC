# VocaLRC

**VocaLRC로 싱크된 LRC 파일을 손쉽게 만들어 보세요. 일본어·한국어·영어 노래를 지원하며, 특히 보컬로이드 곡에 특화되어 있습니다.**

[English](README.md) · [日本語](README.ja.md) · [Model card](docs/model_card.md) · [Evaluation](docs/evaluation.md)

VocaLRC는 노래에 가사 싱크를 맞추는 **ALA**(Automatic Lyrics Alignment, 자동 가사 정렬) 모델과 음원에서 가사를 받아쓰는 **ASR**(Automatic Speech Recognition, 자동 음성 인식) 모델을 제공합니다.

ALA 모델은 가사 줄 단위와 **단어 단위 타이밍**을 모두 자동으로 찾아줍니다. 보컬 분리(MR 제거)나 기존 타임스탬프가 없어도 바로 사용할 수 있습니다.

## 데모

VocaLRC가 찾은 줄·단어·글자 타이밍을 웹 가사 페이지에 표시한 영상입니다. 네 곡 모두 정렬 모델의 학습에 사용하지 않았습니다.

<table>
<tr><td width="50%"><b>보컬로이드</b><br><video src="https://github.com/user-attachments/assets/ddf3c2c6-0701-438c-a4e1-85d4ea751e48" controls></video></td><td width="50%"><b>일본어</b><br><video src="https://github.com/user-attachments/assets/1b93f56f-3b9c-4e07-a3ba-d1605291f4b6" controls></video></td></tr>
<tr><td width="50%"><b>한국어</b><br><video src="https://github.com/user-attachments/assets/612d8d39-fd79-4569-a1b1-0be9d69dd97e" controls></video></td><td width="50%"><b>영어</b><br><video src="https://github.com/user-attachments/assets/66758234-da94-43e0-9f97-bb1530e2d47e" controls></video></td></tr>
</table>

사용한 곡: [アンスロポフォビア feat. 初音ミク](https://www.youtube.com/watch?v=YyX9J1Azkx0) (リスミー, [CC BY 3.0](https://creativecommons.org/licenses/by/3.0/)), [可愛くてごめん feat. ちゅーたん（CV：早見沙織）](https://commons.wikimedia.org/wiki/File:%E5%8F%AF%E6%84%9B%E3%81%8F%E3%81%A6%E3%81%94%E3%82%81%E3%82%93_feat._%E3%81%A1%E3%82%85%E3%83%BC%E3%81%9F%E3%82%93%EF%BC%88CV%EF%BC%9A%E6%97%A9%E8%A6%8B%E6%B2%99%E7%B9%94%EF%BC%89%EF%BC%8FHoneyWorks.webm) (HoneyWorks, [CC BY 3.0](https://creativecommons.org/licenses/by/3.0/)), [아예 (Ah Yeah)](https://commons.wikimedia.org/wiki/File:%28EXID%28%EC%9D%B4%EC%97%91%EC%8A%A4%EC%95%84%EC%9D%B4%EB%94%94%29%29_%EC%95%84%EC%98%88_%28Ah_Yeah%29_Music_Video_%28Official_MV%29.webm) (EXID, [CC BY 3.0](https://creativecommons.org/licenses/by/3.0/)), [Is It Right?](https://www.jamendo.com/track/1559614/is-it-right) (Lower Loveday, [CC BY-SA 3.0](https://creativecommons.org/licenses/by-sa/3.0/)). 곡의 일부에 가사 화면을 더한 영상이며, 각 영상에는 해당 곡의 라이선스가 그대로 적용됩니다.

## 동작 원리

```mermaid
flowchart LR
    A[음원] --> B["Whisper large-v3-turbo<br/>인코더 (가중치 고정)"]
    B --> C[음소 헤드<br/>일본어, 한국어, 영어]
    C --> E[강제 정렬<br/>Forced alignment]
    L[가사] --> E
    E --> F[LRC]
```

가중치가 고정된(frozen) Whisper 인코더가 음원을 30초 단위로 읽어들입니다. 이어서 소형 CTC 헤드가 인코더 출력을 20ms 간격의 발음 확률로 변환하고, 입력된 가사 역시 동일한 발음 단위로 변환합니다. 마지막으로 강제 정렬(Forced alignment)을 통해 곡 전체에서 각 가사 줄이 위치할 최적의 타이밍을 한 번에 찾아냅니다.

## 설치 방법

Python 3.11 이상 환경이 필요합니다.

```bash
pip install git+https://github.com/Backas03/VocaLRC
```

Windows 환경에서 NVIDIA GPU를 사용하려면 위 명령어를 실행하기 전에 CUDA 버전의 [`torch` 및 `torchaudio`](https://pytorch.org/get-started/locally/)를 먼저 설치해 주세요. 미리 설치하지 않으면 CPU 버전으로 설치됩니다.

## 모델

| 모델 | 기능 | 지원 언어 | 예측 단위 | 용량 |
|---|---|---|---|---|
| [`vocalrc-align-v1`](https://huggingface.co/Backas03/vocalrc-align-v1) | ALA | 일본어, 한국어, 영어 | 음소 (Phones) | 25 MB |
| [`vocalrc-transcribe-v1`](https://huggingface.co/Backas03/vocalrc-transcribe-v1) | ASR | 일본어 (한국어·영어도 사용 가능) | 가사 텍스트 | 1.6 GB |

`vocalrc-align-v1`의 인코더(1.6 GB)는 Hugging Face에서 별도로 다운로드됩니다. RTX 5080 기준으로 VRAM을 약 3 GB 사용하며, 4분 길이의 곡을 약 1초 만에 정렬할 수 있습니다. CPU 환경에서는 같은 곡을 처리하는 데 약 40초가 소요됩니다.

## 커맨드라인(CLI) 사용법

```bash
vocalrc align song.mp3 lyrics.txt -o song.lrc
```

음원은 MP3, WAV, FLAC, OGG 형식을 지원하며, `lyrics.txt`에는 한 줄에 가사 한 소절씩 작성해 주세요. `--language` 옵션을 따로 지정하지 않으면 가사 내용을 바탕으로 언어를 자동 판별합니다. `--words` 옵션을 추가하면 단어 단위 타임스탬프까지 함께 생성되며, 전체 옵션은 `vocalrc align --help`로 확인할 수 있습니다.

첫 실행 시 필요한 모델이 자동으로 다운로드되어 `~/.cache/vocalrc`에 저장되며(`VOCALRC_HOME` 환경 변수로 경로 변경 가능), 인코더는 Hugging Face 캐시(`HF_HOME`으로 변경 가능)에 보관됩니다.

## Python 사용법

```python
from vocalrc.aligner import load_aligner
from vocalrc.hub import model_path
from vocalrc.model import pick_device

aligner = load_aligner(model_path(), pick_device(), align_only=True)

lines = open("lyrics.txt", encoding="utf-8").read().splitlines()
for text, line in zip(lines, aligner.align_lines("song.wav", lines)):
    print(line["onset"], line["end"], line["confidence"], text)
```

`song.wav`는 16 kHz 샘플링 레이트여야 합니다. `language="ja"`, `"ko"`, `"en"` 중 하나를 지정하지 않으면 가사 내용을 바탕으로 언어를 자동 판별합니다. 시간은 모두 초(second) 단위로 반환되며, 위치를 찾지 못한 줄은 `onset`이 `None`으로 표시됩니다.

```python
# 단어별 시각 (한국어·영어는 띄어쓰기, 일본어는 사전 기준)
for line in aligner.align_lines("song.wav", lines, words=True):
    for word in line["words"]:
        # end는 목소리가 멈추는 순간
        print(word["text"], word["onset"], word["end"])
        # 글자별 시각 (영어는 h|i|gh|er처럼 발음 단위)
        for letter in word["letters"]:
            print(letter["text"], letter["onset"], letter["end"])
```

`timing="voice"`는 실제 목소리가 시작되는 시점을 반환하며, 기본값인 `"lrc"`는 일반적인 LRC 파일 규격에 맞춰 그보다 약 0.2초 앞선 시점을 반환합니다. `vocalrc.lrc.render`를 사용하면 단어 단위 타임스탬프가 포함된 LRC 텍스트를 손쉽게 만들 수 있습니다.

```python
from vocalrc.lrc import render

result = aligner.align_lines("song.wav", lines, timing="voice", words=True)
print(render([{"text": text, **line} for text, line in zip(lines, result)]))
```

## 정확도 평가 (ALA)

### 시간 오차 분포

테스트 곡 145곡(6,298줄)을 모두 합쳐, 허용 오차 이내에 시작하는 가사 줄의 비율을 나타냈습니다. 수치가 높을수록 좋습니다.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/images/spread-ko-dark.svg">
  <img src="docs/images/spread-ko-light.svg" alt="가사 타이밍: 허용 오차별로 맞은 줄의 비율. VocaLRC, MMS, Whisper large-v3-turbo 비교">
</picture>

아래 그래프는 테스트 세트별로 세 모델을 비교한 결과로 중앙값 오차는 낮을수록, 나머지는 높을수록 좋습니다.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/images/sets-ko-dark.svg">
  <img src="docs/images/sets-ko-light.svg" alt="테스트 세트별 가사 타이밍. VocaLRC, MMS, Whisper large-v3-turbo의 중앙값 오차와 0.1초, 0.3초, 0.5초 이내 비율 비교">
</picture>

인터넷에서 구할 수 있는 LRC 파일은 다른 버전의 음원(무음 구간 길이 차이 등)을 기준으로 제작된 경우가 많아, 위 그래프에서는 곡당 하나의 고정된 시간 편차(shift)를 보정한 뒤 계산했습니다. Jamendo를 제외한 모든 데이터셋은 인터넷에서 수집한 LRC 파일을 기준으로 채점했기 때문에 기준 파일 자체에도 타이밍 오차가 포함되어 있습니다. 또한 Whisper는 전용 정렬 모델이 아니므로, Whisper가 예측한 단어 타임스탬프를 가사에 매칭하여 평가했습니다. 평가 점수를 재현하는 방법은 [docs/evaluation.md](docs/evaluation.md)에서 확인하실 수 있습니다.

<details>
<summary>큰 오차 발생률과 편차 보정 전 결과 자세히 보기</summary>

### 큰 오차 발생률 (Large misses)

기준 시점에서 1초 넘게 벗어나거나 위치를 찾지 못한 줄의 비율입니다. 수치가 낮을수록 좋습니다.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/images/misses-ko-dark.svg">
  <img src="docs/images/misses-ko-light.svg" alt="큰 오차: 1초 넘게 벗어난 줄의 비율. VocaLRC, MMS, Whisper large-v3-turbo 비교">
</picture>

### 곡별 고정 편차를 보정하지 않은 결과

고정된 시간 편차를 보정하지 않은 상태에서 0.3초 이내에 일치하는 비율은 다음과 같습니다.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/images/unshifted-ko-dark.svg">
  <img src="docs/images/unshifted-ko-light.svg" alt="고정 편차 보정 없이 0.3초 안에 맞은 줄. VocaLRC, MMS, Whisper large-v3-turbo 비교">
</picture>

</details>

### 단어 단위 타이밍

수동으로 싱크를 맞춘 Jamendo 20곡(총 5,693개 단어)에 `timing="voice"`를 적용해 단어의 시작 시점과 종료 시점이 허용 오차 이내에 들어온 비율을 나타냈습니다. 수치가 높을수록 좋습니다. 일본어와 한국어는 수동으로 정밀 태깅된 기준 데이터가 없어 측정하지 않았습니다.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/images/words-ko-dark.svg">
  <img src="docs/images/words-ko-light.svg" alt="Jamendo 곡에서 단어의 시작과 종료가 허용 오차 이내에 들어온 비율과 중앙값 오차">
</picture>

## 가사 받아쓰기 (ASR, 실험적 기능)

오디오만으로 가사를 추출하기 위해 일본어 보컬로이드 곡으로 파인튜닝한 별도의 Whisper large-v3 모델 결과입니다. 생성된 가사는 수동 교정이 필요합니다.

```bash
pip install "vocalrc[transcribe] @ git+https://github.com/Backas03/VocaLRC"

vocalrc transcribe song.mp3 -o lyrics.txt
vocalrc align song.mp3 lyrics.txt -o song.lrc
```

정렬하기 전에 `lyrics.txt`의 틀린 부분을 먼저 고쳐 주세요. `--language` 옵션을 따로 지정하지 않으면 음원을 바탕으로 언어를 자동 판별합니다. 모델(`vocalrc-transcribe-v1`, 1.6 GB)은 처음 받아쓰기를 실행할 때 다운로드됩니다.

아래 그래프는 100에서 CER(Character Error Rate, 문자 오류율)을 뺀 정확도로, 수치가 높을수록 좋습니다.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/images/transcription-ko-dark.svg">
  <img src="docs/images/transcription-ko-light.svg" alt="가사 받아쓰기 정확도. VocaLRC, Whisper, Cohere Transcribe 2 비교">
</picture>

이 모델은 한국어와 영어로 학습되지 않았으며, 두 언어에서 Whisper large-v3와의 수치 차이는 통계적으로 유의미하지 않습니다.

† 다른 모델과 상이한 디코딩 도구를 사용하여 평가했으므로, 몇 퍼센트포인트 수준의 차이는 큰 의미가 없습니다.

공개한 모델은 `int8`로 압축한 버전으로, RTX 5080 기준 VRAM을 3.5 GB 사용하며 4분 길이의 곡을 받아쓰는 데 약 12초가 걸립니다. 압축하지 않으면 5.4 GB를 사용하지만 CER은 거의 같습니다(보컬로이드 곡 34.8 %).

<details>
<summary>테스트 세트별 오류율과 VRAM 사용량 자세히 보기</summary>

CER은 수치가 낮을수록 정확합니다. Kana CER은 발음(읽기) 기준으로 비교하므로 한자·가나 표기 차이를 무시합니다. 일본어는 띄어쓰기가 없기 때문에 WER(단어 오류율)은 사용하지 않았습니다.

### 일본어 보컬로이드 29곡

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/images/cer-vocaloid-ko-dark.svg">
  <img src="docs/images/cer-vocaloid-ko-light.svg" alt="보컬로이드 29곡 받아쓰기 오류율. 7개 모델 비교">
</picture>

### 일본어 일반 가수 18곡

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/images/cer-japanese-ko-dark.svg">
  <img src="docs/images/cer-japanese-ko-light.svg" alt="일본어 일반 가수 18곡 받아쓰기 오류율. VocaLRC와 Whisper 비교">
</picture>

### 한국어 및 영어 곡

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/images/cer-korean-english-ko-dark.svg">
  <img src="docs/images/cer-korean-english-ko-light.svg" alt="한국어·영어 곡 받아쓰기 오류율. VocaLRC, Whisper, Cohere Transcribe 2 비교">
</picture>

### 모델 용량 및 VRAM

보컬로이드 곡의 정확도(100에서 CER을 뺀 값)와 VRAM 사용량입니다. 위로 갈수록 정확하고, 왼쪽으로 갈수록 가볍습니다.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/images/vram-ko-dark.svg">
  <img src="docs/images/vram-ko-light.svg" alt="모델별 보컬로이드 받아쓰기 정확도와 VRAM">
</picture>

</details>

## 라이선스

코드, `vocalrc-align-v1`:[MIT License](LICENSE) <br>
`vocalrc-transcribe-v1`: [Apache License 2.0](https://www.apache.org/licenses/LICENSE-2.0) <br>
`vocalrc/cmudict.dict`: (CMU Pronouncing Dictionary) [별도 라이선스](vocalrc/cmudict.LICENSE)
