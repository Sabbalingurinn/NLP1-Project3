"""Part 5: selective prediction ("abstain when unsure") for the logprob prompting classifier.

The confidence is the model's own probability for the predicted label. Thresholds are chosen on the
VALIDATION predictions for a target accuracy and then applied unchanged to the TEST predictions,
so the reported test coverage/accuracy is an honest held-out estimate.

  python -m src.selective --val results/prompting/final-val --test results/prompting/final-test \
      --output results/selective
"""
import argparse
import json
from pathlib import Path

import numpy as np

TARGETS = (0.96, 0.97, 0.98, 0.99)


def load(folder, key="confidence"):
    rows = [json.loads(l) for l in (Path(folder) / "predictions.jsonl").read_text().splitlines()]
    conf = np.array([r[key] for r in rows])
    correct = np.array([r["prediction" if key == "confidence" else "prediction_calibrated"] == r["label"]
                        for r in rows], dtype=float)
    return conf, correct


def curve(conf, correct):
    """Accuracy of the k most confident predictions, for every k."""
    order = np.argsort(-conf, kind="stable")
    cum = np.cumsum(correct[order])
    k = np.arange(1, len(conf) + 1)
    return k / len(conf), cum / k, conf[order]


def threshold_for(conf, correct, target):
    """Lowest confidence threshold whose accepted set reaches the target accuracy (largest coverage)."""
    coverage, accuracy, sorted_conf = curve(conf, correct)
    ok = np.where(accuracy >= target)[0]
    if len(ok) == 0:
        return None
    return float(sorted_conf[ok.max()])


def apply(conf, correct, threshold):
    keep = conf >= threshold
    return dict(coverage=float(keep.mean()), accuracy=float(correct[keep].mean()) if keep.any() else None,
                abstained=int((~keep).sum()), errors_kept=int((1 - correct[keep]).sum()),
                errors_avoided=int((1 - correct[~keep]).sum()))


def reliability(conf, correct, bins=10):
    edges = np.linspace(0.5, 1.0, bins + 1)
    out = []
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (conf >= lo) & ((conf < hi) | (hi == 1.0))
        if m.any():
            out.append(dict(low=float(lo), high=float(hi), n=int(m.sum()), confidence=float(conf[m].mean()),
                            accuracy=float(correct[m].mean())))
    return out


def plot(test_cov, test_acc, chosen, rel, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    blue, ink, muted, grid = "#257de0", "#191919", "#666666", "#e6e6e6"
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    for ax in axes:
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
        ax.spines["left"].set_color(muted)
        ax.spines["bottom"].set_color(muted)
        ax.tick_params(colors=muted)
        ax.grid(color=grid, linewidth=0.8)
        ax.set_axisbelow(True)
    ax = axes[0]
    start = int(len(test_cov) * 0.3)
    ax.plot(test_cov[start:] * 100, test_acc[start:] * 100, color=blue, linewidth=2)
    for i, (target, res) in enumerate(chosen):
        ax.plot(res["coverage"] * 100, res["accuracy"] * 100, "o", color=blue, markersize=8,
                markeredgecolor="white", markeredgewidth=2, zorder=3)
        ax.annotate(f"threshold set for {target:.0%} on validation\n→ test: answers {res['coverage']:.0%}, "
                    f"accuracy {res['accuracy']:.1%}", (res["coverage"] * 100, res["accuracy"] * 100),
                    xytext=(32 + 8 * i, 95.6 + 0.9 * i), textcoords="data", ha="left", fontsize=8.5, color=ink,
                    arrowprops=dict(arrowstyle="-", color=muted, linewidth=0.8))
    ax.annotate(f"answer everything: {test_acc[-1]:.1%}", (100, test_acc[-1] * 100), xytext=(72, 94.6),
                textcoords="data", fontsize=8.5, color=ink, arrowprops=dict(arrowstyle="-", color=muted, linewidth=0.8))
    ax.set_xlabel("Coverage: share of test reviews answered (%)", color=ink)
    ax.set_ylabel("Accuracy on answered reviews (%)", color=ink)
    ax.set_title("Abstaining on low-confidence reviews (test set)", color=ink, loc="left", fontsize=11)
    ax = axes[1]
    mids = [(b["low"] + b["high"]) / 2 * 100 for b in rel]
    ax.bar(mids, [b["accuracy"] * 100 for b in rel], width=4.2, color=blue)
    ax.plot([50, 100], [50, 100], color=muted, linewidth=1.2, linestyle="--")
    ax.text(53, 58, "perfect calibration", color=muted, fontsize=8.5, rotation=24)
    for m, b in zip(mids, rel):
        ax.text(m, b["accuracy"] * 100 + 1.5, f"n={b['n']}", ha="center", fontsize=7, color=ink, va="bottom")
    ax.set_xlim(50, 100)
    ax.set_ylim(0, 105)
    ax.set_xlabel("Model confidence (%)", color=ink)
    ax.set_ylabel("Actual accuracy in bin (%)", color=ink)
    ax.set_title("Is the confidence trustworthy? (test set)", color=ink, loc="left", fontsize=11)
    fig.tight_layout()
    fig.savefig(path, dpi=200)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--val", required=True)
    parser.add_argument("--test", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    out = Path(args.output)
    out.mkdir(parents=True, exist_ok=True)
    result = {"note": "thresholds chosen on validation, applied unchanged to test"}
    for key in ("confidence", "confidence_calibrated"):
        vc, vk = load(args.val, key)
        tc, tk = load(args.test, key)
        rows = []
        for target in TARGETS:
            t = threshold_for(vc, vk, target)
            if t is None:
                continue
            rows.append(dict(target=target, threshold=t, validation=apply(vc, vk, t), test=apply(tc, tk, t)))
        cov, acc, _ = curve(tc, tk)
        aurc = float(np.mean(1 - acc))  # area under the risk-coverage curve (lower is better)
        result[key] = dict(test_full_accuracy=float(tk.mean()), aurc_test=aurc, operating_points=rows,
                           reliability_test=reliability(tc, tk))
        if key == "confidence":
            plot(cov, acc, [(r["target"], r["test"]) for r in rows if r["target"] in (0.98, 0.99)],
                 result[key]["reliability_test"], out / "selective_prediction.png")
    (out / "selective.json").write_text(json.dumps(result, indent=2))
    for key in ("confidence", "confidence_calibrated"):
        print(f"[{key}] full test accuracy {result[key]['test_full_accuracy']:.4f}  AURC {result[key]['aurc_test']:.4f}")
        for r in result[key]["operating_points"]:
            t = r["test"]
            print(f"  target {r['target']:.0%} (threshold {r['threshold']:.3f}): test coverage {t['coverage']:.1%}, "
                  f"accuracy {t['accuracy']:.2%}, errors avoided {t['errors_avoided']}, kept {t['errors_kept']}")


if __name__ == "__main__":
    main()
