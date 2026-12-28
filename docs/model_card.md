# Model card

VocaLRC finds when each line of given lyrics is sung, and a second model writes down the lyrics of a song. Usage
and accuracy are in the [README](../README.md).

## Alignment model

`vocalrc-align-v1` is a small CTC head (25 MB) on the frozen encoder of
[Whisper large-v3-turbo](https://huggingface.co/openai/whisper-large-v3-turbo), which is downloaded separately.
It predicts phones for Japanese, Korean and English, and also holds a voice detector that marks where a sung
word ends.

### Training data

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="images/training-en-dark.svg">
  <img src="images/training-en-light.svg" alt="Songs, lyric lines and hours of audio in the training data for Japanese Vocaloid songs, Korean and English">
</picture>

The head was trained on the Japanese songs first and then on all three languages.

- Audio came from YouTube, and lyrics from [VocaDB](https://vocadb.net) and [LRCLIB](https://lrclib.net).
- **The licences of the individual songs were not checked.** No audio or lyrics are distributed here.
- Line times came from LRCLIB for Japanese, and from
  [Cohere Transcribe 2](https://huggingface.co/CohereLabs/cohere-transcribe-2.0) (Apache 2.0) for Korean and English.
- The voice detector was trained on 471 songs.
- None of the evaluation songs is in the training data.
- `scripts/train_joint.py` trained the alignment head. The scripts that built its training data and trained
  the voice detector are not included.

## Transcription model

`vocalrc-transcribe-v1` is [Whisper large-v3](https://huggingface.co/openai/whisper-large-v3) fine-tuned with LoRA (rank 32,
6,000 steps) on Japanese Vocaloid songs, merged and stored in `int8` for CTranslate2 (1.6 GB). Like Whisper large-v3
it is licensed under the [Apache License 2.0](https://www.apache.org/licenses/LICENSE-2.0).

### Training data

48,000 windows of up to 30 seconds were drawn from 11,325 Japanese Vocaloid songs.

- The audio and lyrics came from the same places as above, and **the licences of the individual songs were not
  checked** here either.
- Line times came from LRCLIB where it has synced lyrics, and from an earlier VocaLRC alignment model for the rest.
- None of the evaluation songs is in the training data.

## Removal requests

To have a song left out of future training, open an issue with its title and artist.
