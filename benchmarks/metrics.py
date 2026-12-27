"""Deterministic local scores. Unparsed answers stay in the denominator."""

import re
import unicodedata
from collections import defaultdict
from statistics import mean
from string import ascii_uppercase


def words(text):
    return re.findall(r"[a-z0-9]+(?:'[a-z0-9]+)?", unicodedata.normalize("NFKC", text).lower())


def edits(reference, hypothesis):
    previous = list(range(len(hypothesis) + 1))
    for i, word in enumerate(reference, 1):
        current = [i]
        for j, other in enumerate(hypothesis, 1):
            current.append(min(current[-1] + 1, previous[j] + 1, previous[j - 1] + (word != other)))
        previous = current
    return previous[-1]


def final_answer(text):
    text = re.sub(r"<think>.*?</think>", "", text, flags=re.S | re.I).strip()
    if re.search(r"</?think>", text, re.I):
        return ""
    tags = re.findall(r"<answer>(.*?)</answer>", text, re.S | re.I)
    if tags:
        markers = re.findall(r"</?answer>", text, re.I)
        return tags[0].strip() if len(markers) == 2 else ""
    if re.search(r"</?answer>", text, re.I):
        return ""
    text = text.replace("**", "").strip()
    parts = re.split(r"(?im)^\s*(?:final )?answer\s*:\s*", text)
    return parts[-1].strip() if len(parts) <= 2 else ""


def label(text, choices):
    text = re.sub(r"\\boxed\{([A-Z])\}", r"\1", text.strip(" $"))
    match = re.fullmatch(r"\(?([A-Z])\)?[.]?", text, re.I)
    if match and match[1].upper() in ascii_uppercase[:len(choices)]:
        return match[1].upper()
    matches = [k for k, v in zip(ascii_uppercase, choices) if v and text.casefold() == v.strip().casefold()]
    return matches[0] if len(matches) == 1 else None


def option_text(text, choices):
    """Accept a leading option label only when it agrees with the accompanying text."""
    parts = []
    for line in text.strip().splitlines():
        value = line.strip().casefold()
        if not value:
            continue
        if value not in [s.strip().casefold() for s in choices]:
            match = re.fullmatch(r"(?:\(([a-z])\)|([a-z])[.:])\s*(.+)", value)
            if match:
                index = ord(match[1] or match[2]) - ord("a")
                if index >= len(choices) or match[3].strip() != choices[index].strip().casefold():
                    return None
                value = match[3].strip()
        parts.append(value)
    return sorted(parts)


def score(name, row):
    text = row["prediction"]
    ref = row["reference"]
    if name == "librispeech":
        return {"edits": edits(words(ref), words(text)), "words": len(words(ref))}
    if name in ("big_bench_audio", "mer_unibench") or (name == "mmau_pro" and row["subset"] != "closed"):
        return {"final": final_answer(text), "pending_judge": True}
    answer = final_answer(text)
    if name in ("mmau", "mmar", "mmau_pro"):
        choices = row["choices"]
        parsed, gold = option_text(answer, choices), option_text(ref, choices)
        options = {s.strip().casefold() for s in choices}
        mismatch = not gold or any(part not in options for part in gold)
        if not parsed or any(part not in options for part in parsed):
            parsed = None
        return {"final": answer if parsed else None, "correct": bool(parsed) and parsed == gold,
                "reference_mismatch": mismatch}
    answer = label(answer, row["choices"])
    return {"final": answer, "correct": answer == ref}


def summarize(rows):
    if not rows:
        raise ValueError("No examples found")
    summary = {"examples": len(rows), "truncated": sum(r["truncated"] for r in rows)}
    if "edits" in rows[0]:
        summary["wer_pct"] = 100 * sum(r["edits"] for r in rows) / sum(r["words"] for r in rows)
        return summary
    pending = sum(r.get("pending_judge", False) for r in rows)
    summary["pending_judge"] = pending
    scored = [r for r in rows if "correct" in r]
    if scored:
        summary["scored"] = len(scored)
        summary["correct"] = sum(r["correct"] for r in scored)
        closed = rows[0]["benchmark"] == "mmau_pro"
        summary["closed_accuracy_pct" if closed else "accuracy_pct"] = 100 * summary["correct"] / len(scored)
        summary["unparsed"] = sum(not r["final"] for r in scored)
        if "reference_mismatch" in scored[0]:
            summary["reference_mismatch"] = sum(r["reference_mismatch"] for r in scored)
        if rows[0]["benchmark"] == "mmlu_redux":
            subjects = defaultdict(list)
            for row in scored:
                subjects[row["subset"]].append(row["correct"])
            summary["subject_macro_pct"] = 100 * mean(mean(v) for v in subjects.values())
    return summary
