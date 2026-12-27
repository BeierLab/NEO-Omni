"""Run one local benchmark split and write one JSON record per prediction."""

import argparse
import json
from itertools import islice
from pathlib import Path

from . import data, video
from .metrics import score, summarize

LOADERS = {
    "librispeech": data.librispeech,
    "mmau": data.mmau,
    "mmau_pro": data.mmau_pro,
    "mmar": data.mmar,
    "mmsu": data.mmsu,
    "big_bench_audio": data.big_bench_audio,
    "daily_omni": data.daily_omni,
    "worldsense": video.worldsense,
    "video_holmes": video.video_holmes,
    "jointavbench": video.jointavbench,
    "omnivideobench": video.omnivideobench,
    "mer_unibench": data.mer_unibench,
    "mmlu_redux": data.mmlu_redux,
}


def examples(name, root, mode):
    if name in ("mer_unibench", "mmlu_redux"):
        return LOADERS[name](root, mode)
    return LOADERS[name](root)


def settings(name, mode=None):
    if name == "mmlu_redux" and mode != "direct":
        return dict(mode=mode or "unstructured", max_new_tokens=16384, temperature=0.6,
                    repetition_penalty=1.05)
    if name == "mer_unibench":
        return dict(mode=mode or "structured", max_new_tokens=2048)
    if mode not in (None, "direct"):
        raise ValueError("This benchmark has a fixed answer format")
    if name == "big_bench_audio" and mode is None:
        return dict(mode="assistant", max_new_tokens=2048)
    budgets = {"mmlu_redux": 256, "librispeech": 1024, "mmau_pro": 2048, "big_bench_audio": 2048}
    return dict(mode="direct", max_new_tokens=budgets.get(name, 128),
                repetition_penalty=1.05 if name == "librispeech" else 1.0)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("benchmark", choices=LOADERS)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--mode", choices=("direct", "structured", "unstructured"))
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--limit", type=int)
    args = parser.parse_args()
    name = args.benchmark
    config = settings(name, args.mode)
    if args.limit is not None and args.limit < 1:
        parser.error("--limit must be positive")
    if args.output.exists():
        parser.error("Choose a new output path")
    from neo_omni import NeoOmni
    model = NeoOmni.from_pretrained(args.checkpoint, args.device)
    samples = examples(name, args.data, config["mode"])
    rows, seen = [], set()
    args.output.parent.mkdir(exist_ok=True, parents=True)
    with args.output.open("x", encoding="utf-8") as out:
        for item in islice(samples, args.limit):
            if item.id in seen:
                raise ValueError(f"Duplicate sample ID: {item.id}")
            seen.add(item.id)
            result = model.generate(item.question, **item.inputs, **config)
            row = dict(benchmark=name, id=item.id, subset=item.subset, reference=item.reference,
                       choices=item.choices, settings=config, model=args.checkpoint.name, **result)
            row.update(score(name, row))
            print(json.dumps(row, ensure_ascii=False), file=out, flush=True)
            rows.append(row)
    print(json.dumps(dict(benchmark=name, limit=args.limit, **summarize(rows)), indent=2))


if __name__ == "__main__":
    main()
