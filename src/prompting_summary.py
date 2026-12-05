"""Collect prompting results into one table.

  python -m src.prompting_summary results/prompting            # every run below this folder
  python -m src.prompting_summary results/prompting --csv results/prompting/summary.csv

Runs whose names differ only by `-seedN` are also grouped: mean and standard deviation
across seeds show how much a setting depends on the particular demos / samples drawn.
"""
import argparse
import csv
import json
import re
import statistics
from pathlib import Path

KEYS = ("framing", "instruction", "mcq_order", "shots", "demo_selection", "demo_order", "demo_seed", "order_seed",
        "do_sample", "temperature", "top_p", "top_k", "repetition_penalty", "samples", "seed")


def collect(root):
    rows = []
    for path in sorted(Path(root).rglob("metrics.json")):
        m = json.loads(path.read_text())
        if "prompting_config" not in m:
            continue
        cfg = m["prompting_config"]
        rows.append({"run": str(path.parent.relative_to(root)), **{k: cfg.get(k) for k in KEYS},
                     "examples": m["examples"], "accuracy": m["accuracy"], "macro_f1": m["macro_f1"],
                     "f1_ci_low": m["macro_f1_ci95"][0], "f1_ci_high": m["macro_f1_ci95"][1],
                     "invalid": m["invalid"], "lenient_macro_f1": (m.get("lenient") or {}).get("macro_f1"),
                     "ece": m.get("ece"), "calibrated_macro_f1": (m.get("calibrated") or {}).get("macro_f1"),
                     "content_free_p_positive": m.get("content_free_p_positive"), "mean_prompt_tokens": round(m["mean_prompt_tokens"], 1),
                     "seconds_per_example": round(m["seconds_per_example"], 3)})
    return rows


def grouped(rows):
    groups = {}
    for r in rows:
        groups.setdefault(re.sub(r"-seed\d+$", "", r["run"]), []).append(r)
    out = []
    for name, members in groups.items():
        f1 = [m["macro_f1"] for m in members]
        out.append({"setting": name, "runs": len(members), "macro_f1_mean": statistics.mean(f1),
                    "macro_f1_sd": statistics.stdev(f1) if len(f1) > 1 else 0.0,
                    "macro_f1_min": min(f1), "macro_f1_max": max(f1),
                    "invalid_mean": statistics.mean(m["invalid"] for m in members),
                    "calibrated_f1_mean": (statistics.mean(c) if (c := [m["calibrated_macro_f1"] for m in members
                                           if m["calibrated_macro_f1"] is not None]) else None),
                    "seconds_per_example": statistics.mean(m["seconds_per_example"] for m in members)})
    return out


def table(rows, cols):
    fmt = lambda v: f"{v:.4f}" if isinstance(v, float) else ("-" if v is None else str(v))
    lines = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    lines += ["| " + " | ".join(fmt(r[c]) for c in cols) + " |" for r in rows]
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root")
    parser.add_argument("--csv")
    args = parser.parse_args()
    rows = collect(args.root)
    if not rows:
        raise SystemExit("No prompting metrics found")
    print(table(rows, ["run", "framing", "shots", "accuracy", "macro_f1", "f1_ci_low", "f1_ci_high", "calibrated_macro_f1", "invalid",
                       "mean_prompt_tokens", "seconds_per_example"]))
    print()
    print(table(grouped(rows), ["setting", "runs", "macro_f1_mean", "macro_f1_sd", "macro_f1_min", "macro_f1_max",
                                "calibrated_f1_mean", "invalid_mean", "seconds_per_example"]))
    if args.csv:
        with open(args.csv, "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)


if __name__ == "__main__":
    main()
