"""Read local benchmark releases. Keep references separate from questions and media."""

import io
import re
import json
from collections import Counter
from dataclasses import dataclass, field
from string import ascii_uppercase

import pyarrow as pa
import pyarrow.parquet as pq


@dataclass
class Example:
    id: str
    question: str
    reference: str | float | list
    inputs: dict = field(default_factory=dict)
    choices: list = field(default_factory=list)
    subset: str = ""


def parquet(paths):
    for path in sorted(paths):
        for batch in pq.ParquetFile(path).iter_batches(batch_size=16):
            yield from batch.to_pylist()


def audio(value):
    return {"audio": io.BytesIO(value["bytes"])}


def options(choices):
    return "\n".join(f"{label}. {text}" for label, text in zip(ascii_uppercase, choices))


def librispeech(root):
    for row in parquet(root.glob("*.parquet")):
        yield Example(row["id"], "Transcribe the speech in this audio.", row["text"], audio(row["audio"]))


def mmau(root):
    for row in parquet([root / "test_mini.parquet"]):
        key = json.loads(row["other_attributes"])["id"]
        labels = row["choices"]
        prompt = (row["instruction"].strip() + "\nOptions:\n" + "\n".join(labels)
                  + "\nAnswer with only the selected option text exactly as listed, without the option label.")
        yield Example(key, prompt, row["answer"].strip()[3:].strip(), audio(row["context"]), [v.strip()[3:].strip() for v in labels])


def mmar(root):
    for row in json.loads((root / "MMAR-meta.json").read_text()):
        choices = row["choices"]
        prompt = ("Answer the following multiple-choice question based on the audio. "
                  "Output only the exact text of the selected option or options, without explanations."
                  f"\n\nQuestion: {row['question']}\n\n{options(choices)}")
        yield Example(row["id"], prompt, row["answer"], {"audio": root / row["audio_path"]}, choices)


def mmsu(root):
    for row in parquet((root / "data").glob("*.parquet")):
        choices = [row[f"choice_{letter}"] or "" for letter in "abcd"]
        prompt = ("Choose the most suitable answer from options A, B, C, and D. "
                  "You must respond with only A, B, C, or D."
                  f"\n\nQuestion: {row['question'].strip()}\n\n{options(choices)}")
        gold = row["answer_gt"].strip()
        matches = [letter for letter, text in zip("ABCD", choices) if text.strip() == gold]
        if len(matches) != 1:
            raise ValueError(f"Ambiguous MMSU reference for {row['id']}")
        yield Example(row["id"], prompt, matches[0], audio(row["audio"]), choices)


def unlabel(values):
    return [re.sub(rf"^{letter}(?:[.):]\s*|\s+)", "", text.strip()).strip()
            for letter, text in zip(ascii_uppercase, values)]


def daily_omni(root):
    seen = Counter()
    for row in json.loads((root / "qa.json").read_text()):
        video = row["video_id"]
        key = f"{video}:{seen[video]}"
        seen[video] += 1
        folder = root / "Videos" / video
        inputs = {"video": folder / f"{video}_video.mp4", "audio": folder / f"{video}_audio.wav"}
        choices = unlabel(row["Choice"])
        prompt = ("Answer the multiple-choice question using the video and its audio. "
                  "Output only one option letter (A, B, C, D), without explanation.\n\n"
                  f"Question: {row['Question'].strip()}\n" + options(choices) + "\nAnswer:")
        yield Example(key, prompt, row["Answer"], inputs, choices)


def corrected_label(row):
    error = row["error_type"].strip().lower()
    if error == "ok":
        return "ABCD"[row["answer"]]
    if error != "wrong_groundtruth" or row["correct_answer"] is None:
        return None
    value = str(row["correct_answer"]).strip()
    if value in list("ABCD"):
        return value
    if value and row["choices"].count(value) == 1:
        return "ABCD"[row["choices"].index(value)]
    try:
        number = float(value)
    except ValueError:
        return None
    return "ABCD"[int(number)] if number in range(4) else None


def mmlu_redux(root, mode):
    for path in sorted(root.glob("*/*.arrow")):
        subject = path.parent.name
        with pa.memory_map(str(path)) as source:
            rows = pa.ipc.open_stream(source).read_all().to_pylist()
        for i, row in enumerate(rows):
            label = corrected_label(row)
            if label is None:
                continue
            prompt = row["question"] + "\n" + options(row["choices"]) + "\n"
            if mode == "direct":
                prompt += "Answer with the option letter."
            else:
                prompt += ('Reason through the problem before giving your final answer. '
                           'End your response with "Answer: X", where X is the letter of the selected option.')
            yield Example(f"mmlu_redux:{subject}:{i}", prompt, label, choices=row["choices"], subset=subject)


def mer_unibench(manifest, mode):
    for line in manifest.read_text().splitlines():
        row = json.loads(line)
        prompt = (f"The subtitle of this video is: <Subtitle>{row['subtitle']}</Subtitle>. "
                  "Now, please answer my question based on all the provided information. "
                  "Please recognize all possible emotional states of the character.")
        if mode == "structured":
            prompt += "\n\nPlace your analysis in <think></think> and the final labels in <answer></answer>."
        inputs = {k: manifest.parent / row[k] for k in ("video", "audio")}
        yield Example(row["id"], prompt, row["reference"], inputs, subset=row["subset"])


def big_bench_audio(root):
    for line in (root / "metadata.jsonl").read_text().splitlines():
        row = json.loads(line)
        yield Example(str(row["id"]), "Follow the spoken instruction in this audio.",
                      row["official_answer"], {"audio": root / row["file_name"]}, subset=row["category"])


def mmau_pro(root):
    for row in parquet([root / "test.parquet"]):
        question = row["question"]
        choices = row["choices"] or []
        category = row["category"]
        if category not in ("open", "instruction following") and len(choices) > 1:
            labels = "\n".join(f"({k}) {v}" for k, v in zip(ascii_uppercase, choices))
            question += (f"\nOptions:\n{labels}\nAnswer with only the selected option text "
                         "exactly as listed, without the option label.")
            category = "closed"
        paths = [root / p for p in row["audio_path"]]
        if not paths:
            raise ValueError(f"Missing audio for {row['id']}")
        yield Example(row["id"], question, row["answer"], {"audio": paths}, choices, category)
