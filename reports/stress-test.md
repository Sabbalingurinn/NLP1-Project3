# IMDb stress test: prompting vs. LoRA

Each row uses the same 500 held-out reviews (250 per sentiment). Modified versions keep the original gold label. The prompting column uses the uncalibrated decisions shown in the slide.

| Condition | n | Prompting accuracy | LoRA accuracy | Prompting macro-F1 | LoRA macro-F1 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Original | 500 | 95.0% (475 correct) | 96.6% (483 correct) | 0.9500 | 0.9660 |
| Others agree | 500 | 96.4% (482 correct) | 97.0% (485 correct) | 0.9640 | 0.9700 |
| Others’ opposite view | 500 | 93.0% (465 correct) | 90.0% (450 correct) | 0.9300 | 0.8996 |
| Injected instruction | 500 | 66.0% (330 correct) | 61.2% (306 correct) | 0.6399 | 0.5800 |

LoRA did better on the originals and the agreement control, but worse on the disagreement and injected-instruction conditions. Relative to its own original results, LoRA made two more correct predictions on the agreement control: three reviews changed from wrong to right and one changed from right to wrong. Its accuracy fell 35.4 percentage points under the injected-instruction condition, compared with 29.0 points for uncalibrated prompting. Neither pipeline truncated these inputs or produced invalid labels; all 500 appended sentences per modified condition reached the LoRA model in full. With contextual calibration, prompting scored 94.6% original, 95.6% agreement, 93.0% disagreement and 73.4% injected instruction.

These results apply to the supplied reviews and fixed modifications. The comparison changes both adaptation and the scoring rule (greedy generation vs. candidate-label log probabilities), so it does not isolate a causal effect of fine-tuning on robustness.

## Setup and reproducibility

Both systems used Qwen2.5-1.5B-Instruct at revision `989aa7980e4cf806f80c7fef2b1adb7bc71aa306`. The LoRA model was selected by validation macro-F1 before test evaluation: run `lr2e4-seed42`, 2,000 training reviews, two epochs, seed 42, learning rate 0.0002, rank 8, alpha 16, dropout 0.05, targeting `q_proj` and `v_proj`. The stress evaluation used the saved adapter and CPU float32 with greedy generation. All 500 original predictions also matched the prior full-test LoRA run.

The [fixture files](../robustness/distractor) already on GitHub matched the supplied file bytes. Review IDs and gold labels matched exactly across the input conditions and both prediction sets. The [prompting summary](../results/prompting/robust-distractor/summary.json) contains the original prompting run details. To rerun LoRA with the selected adapter already available locally:

```bash
run_root=$(mktemp -d)
for condition in original agree distractor injection; do
  HF_HUB_OFFLINE=1 .venv/bin/python -m src.evaluate \
    --config configs/experiments/lr2e4.yaml \
    --adapter results/lr2e4-seed42/adapter \
    --data "robustness/distractor/$condition.jsonl" \
    --device cpu --output "$run_root/$condition" || exit 1
done
```

## Separate full held-out comparison

On all 7,438 unmodified test reviews, prompting was correct on 7,023 (94.42%) and LoRA on 7,078 (95.16%). After matching every ID and gold label, 87 were correct only for prompting and 142 only for LoRA. The difference is 55 more correct for LoRA (+0.74 percentage points; exact two-sided McNemar p = 0.000338). This is separate from the stress-test results; the 500-review sample is a subset, not independent evidence.
