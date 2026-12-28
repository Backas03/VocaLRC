# Evaluation

The timing scores of VocaLRC were measured with the `vocalrc-align-v1` model and the default install.
All scores are in the [README](../README.md).

## Caveats

- Only Jamendo was timed by hand. The other references are LRC files with timing errors of their own.
- Some alignment rules were tuned while looking at these test songs, so unseen songs may score slightly lower.
- Lines that could not be placed count as failures, except in the median error.

## Reproducing

Song lists are in `eval/`. Audio and lyrics have to be obtained separately, and a CUDA GPU is needed:

- `data/eval/<id>.wav`: the song at 16 kHz, with the `id` from the song list.
- `data/eval/<id>.lrc`: the reference. For Jamendo it holds the `start_time` and `lyrics_line` columns of the
  annotated lines; for the other sets it is the LRCLIB entry numbered `lrclib` in the song list.
- `models/vocalrc-align-v1/` and `models/vocalrc-transcribe-v1/`: the unpacked files of the released models.

Then, after `pip install -e .`:

```
python scripts/eval_lines.py vocalrc-align-v1 --sets ja ja2 ko ko2 en en2 jamendo
```

`absolute` in the output is the score without the per-song correction, and `raw` is the score with it.

Word times are scored against the hand-timed annotations of
[JamendoLyrics](https://huggingface.co/datasets/jamendolyrics/jamendolyrics), whose `annotations` folder goes in
`data/jamendo`:

```
python scripts/eval_words.py vocalrc-align-v1
```

The script uses `timing="voice"`. How long a word is held after its last sound was set on these same songs.
The voice detector that extends held words was trained on 471 songs outside the evaluation sets.

## Transcription

The transcription scores of VocaLRC and the Whisper scores without † come from these commands, after
`pip install -e ".[transcribe]" pykakasi`:

```
python scripts/eval_transcribe.py vocalrc-transcribe-v1
python scripts/eval_transcribe.py large-v3 --compute-type float16
python scripts/eval_transcribe.py large-v3-turbo --compute-type float16
```

The language is given, the beam size is 5, and every song counts equally in the averages. faster-whisper retries
difficult parts with random sampling, so the scores change from run to run: Whisper large-v3-turbo had a CER of 17.7 %
and 20.7 % on the Korean songs in two runs.
