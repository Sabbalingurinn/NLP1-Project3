"""Evaluate paired IMDb robustness datasets using one loaded adapter."""
import argparse
import json
from pathlib import Path

from .dataset import external_rows
from .evaluate import score
from .inference import encode
from .model import hardware, stack
from .utils import config, dump


def load_predictions(path):
    with path.open(encoding="utf-8") as f:
        return {str(row["id"]): row for row in map(json.loads, f)}


def compare(original, variant):
    if original.keys() != variant.keys():
        raise ValueError("Paired datasets must have identical IDs")
    counts = {"flips": 0, "correct_to_wrong": 0, "wrong_to_correct": 0}
    for key, before in original.items():
        after = variant[key]
        if before["label"] != after["label"]:
            raise ValueError(f"Paired label mismatch for {key}")
        a, b, label = before["prediction"], after["prediction"], before["label"]
        counts["flips"] += a != b
        counts["correct_to_wrong"] += a == label and b != label
        counts["wrong_to_correct"] += a != label and b == label
    counts.update(examples=len(original), flip_rate=counts["flips"] / len(original))
    return counts


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", default="robustness/imdb-pilot")
    parser.add_argument("--adapter", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--device", default="auto", choices=["auto", "cpu", "mps", "cuda"])
    args = parser.parse_args()
    data = Path(args.data_dir)
    datasets = {name: external_rows(data / f"{name}.jsonl") for name in ("original", "typos", "paraphrases")}
    original_labels = {str(r["id"]): r["label"] for r in datasets["original"]}
    for name in ("typos", "paraphrases"):
        if {str(r["id"]): r["label"] for r in datasets[name]} != original_labels:
            raise ValueError(f"{name} must have the same IDs and labels as original")
    adapter = Path(args.adapter)
    cfg = json.loads((adapter.parent / "resolved-config.json").read_text())
    device, dtype = hardware(args.device, "auto")
    model, tok, revision = stack(cfg, device, dtype, str(adapter))
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=False)
    summary = {"adapter": str(adapter), "model": cfg["model"], "revision": revision,
               "data_dir": str(data), "warning": "Paraphrase labels and meaning require human review.", "conditions": {}}
    for name, rows in datasets.items():
        dest = output / name
        dest.mkdir()
        features = [encode(tok, r["text"], r["label"], cfg["max_length"]) for r in rows]
        result = score(model, tok, rows, features, dest, device)
        dump(dest / "metrics.json", result)
        summary["conditions"][name] = result
        print(f"Completed {name}: {len(rows)} reviews", flush=True)
    base = load_predictions(output / "original" / "predictions.jsonl")
    summary["paired"] = {name: compare(base, load_predictions(output / name / "predictions.jsonl"))
                         for name in ("typos", "paraphrases")}
    dump(output / "summary.json", summary)


if __name__ == "__main__":
    main()
