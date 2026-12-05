"""Freeze the final prompting configuration with a rule fixed BEFORE looking at the test split.

Rule: among the deterministic logprob runs of the ablations (exp1-exp4, exp6; 500 validation
reviews), take the run with the highest macro-F1; if runs are within 0.001, prefer the one with
fewer prompt tokens (cheaper). Logprob only: always valid output, deterministic, and it gives the
confidence scores that Part 5 needs. Writes the chosen overrides to configs/prompting/final_choice.txt.

  python -m src.select_final results/prompting
"""
import argparse
import json
from pathlib import Path

KEYS = ("framing", "instruction", "shots", "demo_selection", "demo_order", "demo_seed", "order_seed",
        "demo_max_words", "review_tokens", "contextual_calibration")
EXPERIMENTS = ("exp1", "exp2", "exp3", "exp4", "exp6")


def candidates(root):
    out = []
    for exp in EXPERIMENTS:
        for path in sorted((Path(root) / exp).glob("*/metrics.json")):
            m = json.loads(path.read_text())
            cfg = m.get("prompting_config", {})
            if cfg.get("framing") == "logprob" and cfg.get("samples", 1) == 1:
                out.append(dict(run=f"{exp}/{path.parent.name}", macro_f1=m["macro_f1"], accuracy=m["accuracy"],
                                ci=m["macro_f1_ci95"], tokens=m["mean_prompt_tokens"],
                                seconds=m["seconds_per_example"], cfg=cfg))
    return out


def choose(runs, tolerance=0.001):
    best = max(r["macro_f1"] for r in runs)
    close = [r for r in runs if r["macro_f1"] >= best - tolerance]
    return min(close, key=lambda r: r["tokens"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root")
    parser.add_argument("--out", default="configs/prompting/final_choice.txt")
    args = parser.parse_args()
    runs = candidates(args.root)
    if not runs:
        raise SystemExit("No logprob ablation runs found")
    pick = choose(runs)
    overrides = " ".join(f"{k}={json.dumps(pick['cfg'][k]) if isinstance(pick['cfg'][k], bool) else pick['cfg'][k]}"
                         for k in KEYS if k in pick["cfg"])
    Path(args.out).write_text(overrides + "\n")
    print(f"chosen: {pick['run']}  macro-F1 {pick['macro_f1']:.4f}  CI {pick['ci'][0]:.4f}-{pick['ci'][1]:.4f}  "
          f"{pick['tokens']:.0f} prompt tokens  {pick['seconds']:.2f}s/example")
    print("top 5:")
    for r in sorted(runs, key=lambda r: -r["macro_f1"])[:5]:
        print(f"  {r['run']:<28} {r['macro_f1']:.4f}  tokens {r['tokens']:.0f}")
    print(f"written {args.out}: {overrides}")


if __name__ == "__main__":
    main()
