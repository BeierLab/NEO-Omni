# Evaluate NEO-Omni

Follow the [inference setup](../INFERENCE.md) and run from the repository root. Obtain the datasets separately and extract media archives before running. Start with two examples to check paths and decoding.

```bash
python -m pip install -r benchmarks/requirements.txt
export MODEL=checkpoints/NEO-Omni-2B
python -m benchmarks.run mmau --checkpoint "$MODEL" \
    --data data/MMAU-test-mini --output outputs/mmau-check.jsonl --limit 2
```

Remove `--limit` and choose a new output file for a complete run. Each run loads one model on one device, processes one example at a time and prints a JSON summary. Each JSONL record contains the sample ID, reference, generation settings, raw prediction, truncation flag and scoring fields. Existing files are preserved.

```bash
python -m benchmarks.run librispeech --checkpoint "$MODEL" \
    --data data/librispeech/clean/test --output outputs/test-clean.jsonl
python -m benchmarks.run daily_omni --checkpoint "$MODEL" \
    --data data/Daily-Omni --output outputs/daily.jsonl
python -m benchmarks.run mmlu_redux --checkpoint "$MODEL" \
    --data data/MMLU-Redux-2.0 --mode structured --output outputs/redux-structured.jsonl
```

## Local data layout

Pass the directory containing the listed files to `--data`. MER-UniBench takes a manifest file. See [audio, text and paired media loaders](data.py) and [video loaders](video.py) for exact fields and prompts.

| Name | Files under the input directory | Local metric |
| --- | --- | --- |
| `mmau` | `test_mini.parquet` with embedded audio | Option text accuracy |
| `mmar` | `MMAR-meta.json` and audio at each `audio_path` | Option text accuracy |
| `mmsu` | `data/*.parquet` with embedded audio | Accuracy |
| `mmau_pro` | `test.parquet` and unpacked audio at each listed path | Closed questions only |
| `big_bench_audio` | `metadata.jsonl` and audio at each `file_name` | Predictions for judging |
| `daily_omni` | `qa.json` and `Videos/<id>/<id>_video.mp4` with `<id>_audio.wav` alongside | Accuracy |
| `video_holmes` | `test_Video-Holmes.json` and MP4s named by video ID | Accuracy |
| `worldsense` | `worldsense_qa.json` and MP4s named by video ID | Accuracy without subtitles |
| `jointavbench` | `jointavbench.json` and clips at each `clip_path` | Accuracy |
| `omnivideobench` | `data.parquet` and clips at each `video` path | Accuracy |
| `mer_unibench` | [JSONL manifest](#mer-unibench) | Nine scores after judging |
| `librispeech` | One split of `*.parquet` with `id`, `text` and embedded `audio` | Corpus WER |
| `mmlu_redux` | One Arrow IPC stream per subject at `<subject>/*.arrow` from MMLU-Redux 2.0 | Accuracy and subject macro average |

## Protocol

[Defaults](run.py) use greedy decoding with a 128-token budget for most multiple-choice tasks. Video uses 1 fps and at most 256 uniformly sampled frames. Video-Holmes requests tagged reasoning in the question. LibriSpeech uses 1,024 tokens and a repetition penalty of 1.05. Its WER uses lowercase English words and preserves internal apostrophes. MMAU-Pro and Big Bench Audio allow 2,048 tokens. Big Bench Audio uses the spoken instruction and a generic assistant prompt.

MMLU-Redux keeps valid items and unambiguous ground-truth corrections (5,431 of 5,700 in the tested release). Use `--mode direct` for greedy answers up to 256 tokens. Both `--mode unstructured` (default) and `--mode structured` request a final option letter and allow 16,384 tokens with temperature 0.6, top-p 0.95, top-k 20, repetition penalty 1.05 and seed 42 per example.

[Local scoring](metrics.py) accepts an option letter or unique matching text on letter tasks. For option-text tasks, a leading label must agree with the text. Unparsed responses count as incorrect. Truncated responses are flagged and scored from any recoverable final answer. A `reference_mismatch` flag identifies references that do not match the available choices. These remain in the denominator as errors under strict scoring. Review these rows before comparing with results that use semantic judging or manual corrections.

Big Bench Audio and the open and instruction-following parts of MMAU-Pro return `pending_judge`. The runner never sends predictions to an external service.

## MER-UniBench

Create one JSON object per line. Paths are relative to the manifest. These examples illustrate the three reference types.

```json
{"id":"a","subset":"meld","video":"a.mp4","audio":"a.wav","subtitle":"Great!","reference":"joy"}
{"id":"b","subset":"ovmerdplus","video":"b.mp4","audio":"b.wav","subtitle":"","reference":["sad","angry"]}
{"id":"c","subset":"cmumosi","video":"c.mp4","audio":"c.wav","subtitle":"I liked it.","reference":1.5}
```

```bash
python -m benchmarks.run mer_unibench --checkpoint "$MODEL" \
    --data data/mer/manifest.jsonl --output outputs/mer.jsonl
```

The default uses structured reasoning, subtitles and up to 2,048 tokens. Use `--mode direct` for the direct prompt. Run your judge separately on each extracted `final` answer, keeping the reference hidden. Preserve the ID and exact answer in the judgment file. Use an emotion list for recognition or one of `positive`, `neutral`, `negative` for sentiment.

```json
{"id":"a","final":"The speaker sounds happy.","emotions":["happy"]}
{"id":"b","final":"Sad and angry.","emotions":["sad","angry"]}
{"id":"c","final":"Pleased.","sentiment":"positive"}
```

Supply the AffectGPT emotion wheel directory containing `format.csv`, `synonym.xlsx` and `wheel1.xlsx` through `wheel5.xlsx`.

```bash
python -m benchmarks.mer outputs/mer.jsonl outputs/judgments.jsonl data/emotion_wheel
```

The [scorer](mer.py) averages five emotion wheels for OV-MERD+ F1 and basic emotion hit rate (`mer2023`, `mer2024`, `meld`, `iemocapfour`). Sentiment uses weighted F1 on positive vs. non-positive predictions after excluding zero references (`cmumosi`, `cmumosei`, `sims`, `simsv2`). The nine-way mean requires matching judgments and the expected sample counts for all nine subsets (12,799 total). Use the same judge and extraction protocol across models.
