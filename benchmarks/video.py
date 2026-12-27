"""Video QA on extracted local clips, without subtitles."""

import json
import re
from collections import Counter
from pathlib import Path
from string import ascii_uppercase

from .data import Example, options, parquet, unlabel


def clip_index(root):
    clips = {}
    for path in root.rglob("*.mp4"):
        if path.stem in clips:
            raise ValueError(f"Duplicate video ID: {path.stem}")
        clips[path.stem] = path
    return clips


def worldsense(root):
    clips = clip_index(root)
    for video, row in json.loads((root / "worldsense_qa.json").read_text()).items():
        tasks = [k for k in row if re.fullmatch(r"task\d+", k)]
        for key in sorted(tasks, key=lambda k: int(k[4:])):
            task = row[key]
            choices = unlabel(task["candidates"])
            letters = ", ".join(ascii_uppercase[:len(choices)])
            prompt = ("Examine the entire video carefully, including its corresponding audio. "
                      "Select the option that best answers the question from your observations. "
                      f"Respond with only its letter ({letters}).\n\n"
                      f"Question: {task['question'].strip()}\n{options(choices)}\nAnswer:")
            yield Example(f"{video}:{key}", prompt, task["answer"], {"video": clips[video]}, choices)


def video_holmes(root):
    clips = clip_index(root)
    for row in json.loads((root / "test_Video-Holmes.json").read_text()):
        choices = row["Options"]
        answers = ", ".join(f"{k}: {v.strip()}" for k, v in choices.items())
        prompt = ("Use the supplied video to reason through this single-choice question. "
                  "Put your reasoning inside <think> and </think>, followed by the final "
                  "option letter inside <answer> and </answer>. "
                  f"Question: {row['Question'].strip()}. Options: {answers}. Your answer:")
        yield Example(str(row["Question ID"]), prompt, row["Answer"],
                      {"video": clips[row["video ID"]]}, list(choices.values()))


def jointavbench(root):
    for row in json.loads((root / "jointavbench.json").read_text()):
        choices = [s.strip() for s in row["options"]]
        prompt = ("Watch the video carefully and answer the question with correct option letter "
                  f"(e.g., 'A').\nQuestion: {row['question'].strip()}\n{options(choices)}\nAnswer:")
        yield Example(row["qid"], prompt, row["answer_label"], {"video": root / row["clip_path"]}, choices)


def omnivideobench(root):
    seen = Counter()
    for row in parquet([root / "data.parquet"]):
        video_id = Path(row["video"]).stem
        key = f"{video_id}:{seen[video_id]}"
        seen[video_id] += 1
        choices = unlabel(row["options"])
        prompt = (f"Use the provided video to answer this question:\n\nQuestion:\n{row['question'].strip()}\n\n"
                  f"Options:\n{options(choices)}\n\n"
                  "Answer with the option's letter directly(e.g., A, B, C, or D). "
                  "Choose the most likely option even if video access is limited; "
                  "do not explain an inability to choose.")
        yield Example(key, prompt, row["correct_option"],
                      {"video": root / row["video"]}, choices)
