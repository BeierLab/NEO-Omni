"""Score MER-UniBench with external judgments and the AffectGPT emotion wheels."""

import argparse
from collections import Counter, defaultdict
import csv
import json
import math
from pathlib import Path
import re
from statistics import mean

import openpyxl
from sklearn.metrics import f1_score

SPLIT_SIZES = {
    "mer2023": 411, "mer2024": 1169, "meld": 2610, "iemocapfour": 1241,
    "cmumosi": 686, "cmumosei": 4659, "sims": 457, "simsv2": 1034, "ovmerdplus": 532,
}
SENTIMENT = {"cmumosi", "cmumosei", "sims", "simsv2"}
BASIC = {"mer2023", "mer2024", "meld", "iemocapfour"}


def terms(value):
    return [s.strip().lower() for s in re.split(r"""['",]""", (value or "").strip("[]")) if s.strip()]


def spreadsheet(path):
    book = openpyxl.load_workbook(path, read_only=True, data_only=True)
    try:
        rows = book.active.values
        columns = next(rows)
        for row in rows:
            yield dict(zip(columns, row))
    finally:
        book.close()


def mappings(root):
    forms, synonyms = defaultdict(set), defaultdict(set)
    with (root / "format.csv").open(encoding="utf-8-sig") as f:
        for row in csv.DictReader(f):
            for form in terms(row["format"]) + [row["name"]]:
                forms[form].add(row["name"])
    for row in spreadsheet(root / "synonym.xlsx"):
        for i in range(1, 9):
            word = row[f"word_run{i}"].strip().lower()
            for term in terms(row[f"synonym_run{i}"]) + [word]:
                synonyms[term].add(word)
    for i in range(1, 6):
        clusters, levels = {}, {}
        for row in spreadsheet(root / f"wheel{i}.xlsx"):
            levels.update({k: v.lower().strip() for k, v in row.items() if k and v})
            for name in ("level1", "level2", "level3"):
                if name in levels:
                    clusters[levels[name]] = levels["level1"]
        mapping = {}
        for form, words in forms.items():
            matches = {v for word in words for v in synonyms[word] if v in clusters}
            if matches:
                mapping[form] = clusters[min(matches)]
        yield mapping


def wheel_score(pairs, mapping, fine):
    def project(labels):
        return {mapping[t] for label in labels if (t := label.lower().strip()) in mapping}

    projected = [(project(ref if fine else [ref]), project(pred)) for ref, pred in pairs]
    valid = [(gt, pred) for gt, pred in projected if gt]
    if not valid:
        raise ValueError("No mapped ground truth for this wheel")
    if not fine:
        return mean(bool(gt & pred) for gt, pred in valid)
    precision = mean(len(gt & pred) / max(1, len(pred)) for gt, pred in valid)
    recall = mean(len(gt & pred) / len(gt) for gt, pred in valid)
    return 2 * precision * recall / (precision + recall) if precision + recall else 0.0


def keyed(path):
    rows = {}
    for line in path.read_text().splitlines():
        row = json.loads(line)
        if row["id"] in rows:
            raise ValueError(f"Duplicate ID: {row['id']}")
        rows[row["id"]] = row
    return rows


def evaluate(predictions, judgments, wheels):
    if not predictions or predictions.keys() != judgments.keys():
        raise ValueError("Each prediction needs exactly one judgment")
    groups = defaultdict(list)
    for key, row in predictions.items():
        subset, ref, judge = row["subset"], row["reference"], judgments[key]
        if judge["final"] != row["final"]:
            raise ValueError(f"Judgment for a different answer: {key}")
        if subset in SENTIMENT:
            if judge["sentiment"] not in ("positive", "negative", "neutral") or not math.isfinite(ref):
                raise ValueError(f"Invalid sentiment: {key}")
            if ref != 0:
                groups[subset].append((ref > 0, judge["sentiment"] == "positive"))
        elif subset in BASIC or subset == "ovmerdplus":
            if subset in BASIC and not isinstance(ref, str):
                raise ValueError(f"Expected one emotion label: {key}")
            if subset == "ovmerdplus" and (not isinstance(ref, list) or not all(isinstance(x, str) for x in ref)):
                raise ValueError(f"Expected a list of reference labels: {key}")
            labels = judge["emotions"]
            if not isinstance(labels, list) or not all(isinstance(x, str) for x in labels):
                raise ValueError(f"Invalid emotions: {key}")
            groups[subset].append((ref, labels))
        else:
            raise ValueError(f"Unknown subset: {subset}")
    maps = list(mappings(wheels))
    scores = {}
    for subset, pairs in groups.items():
        if subset in SENTIMENT:
            value = f1_score(*zip(*pairs), average="weighted", zero_division=0)
        else:
            value = mean(wheel_score(pairs, m, subset == "ovmerdplus") for m in maps)
        scores[subset] = 100 * value
    counts = Counter(row["subset"] for row in predictions.values())
    if counts == SPLIT_SIZES and scores.keys() == SPLIT_SIZES.keys():
        scores["mean"] = mean(scores.values())
    return scores


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("predictions", type=Path)
    parser.add_argument("judgments", type=Path)
    parser.add_argument("wheels", type=Path)
    args = parser.parse_args()
    print(json.dumps(evaluate(keyed(args.predictions), keyed(args.judgments), args.wheels), indent=2))
