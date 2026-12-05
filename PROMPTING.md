# Zero- and few-shot prompting (Part 1)

Same frozen base model as the fine-tuning (Qwen2.5-1.5B-Instruct, pinned revision in
`configs/baseline.yaml`), no adapter. Code: `src/prompting.py`; settings: `configs/prompting/`.

## Three framings (`framing`)

| framing | what the model does | prediction |
|---|---|---|
| `generate` | writes an answer | strict parser from `src/inference.py` (same as the LoRA evaluation); anything else is invalid. A lenient parse (first label word) is reported separately |
| `mcq` | answers a multiple-choice question with a letter | `mcq_order: PN` swaps the options to check position bias |
| `logprob` | generates nothing | compares log P("Negative") and log P("Positive") as the assistant's answer; always valid, deterministic, gives a confidence |

With `framing: generate`, `instruction: baseline`, `shots: 0`, the prompt is the fine-tuning prompt,
so zero-shot vs. LoRA isolates the effect of training.

## Run order

```bash
# 0. offline check (tiny random model, about 5 s)
python -m unittest tests.test_prompting -v

# 1. smoke on 20 validation reviews: check it runs and note s/example to estimate times
python -m src.prompting --output results/prompting/smoke --set eval_size=20

# 2. ablations on a fixed, balanced 500-review validation subset (one model load per file;
#    re-running the same command skips finished runs, so an interrupted sweep can resume)
python -m src.prompting --variants configs/prompting/exp1_framing_instruction.yaml --output results/prompting/exp1
python -m src.prompting --variants configs/prompting/exp2_shots.yaml               --output results/prompting/exp2
python -m src.prompting --variants configs/prompting/exp3_order.yaml               --output results/prompting/exp3
python -m src.prompting --variants configs/prompting/exp4_selection.yaml           --output results/prompting/exp4
python -m src.prompting --variants configs/prompting/exp5_sampling.yaml            --output results/prompting/exp5
python -m src.prompting --variants configs/prompting/exp6_truncation.yaml          --output results/prompting/exp6
# or all of them at once, Mac kept awake:  bash run_prompting_experiments.sh

# 3. tables (per run, and mean/sd over seeds)
python -m src.prompting_summary results/prompting --csv results/prompting/summary.csv

# 4. freeze the best setting, then once: full validation, held-out test, robustness
python -m src.prompting --output results/prompting/final-val  --set eval_size=null shots=4   # example settings
python -m src.prompting --output results/prompting/final-test --split test --set shots=4
python -m src.prompting --output results/prompting/robustness --robustness-dir robustness/imdb-pilot --set shots=4
python -m src.prompting --output results/prompting/goemotions --data robustness/goemotions-pilot/goemotions.jsonl --set shots=4
```

Each run writes `predictions.jsonl` (id, label, prediction, confidence or raw output) and
`metrics.json` (accuracy, macro-F1, bootstrap 95% CIs, invalid count, ECE for confidences,
time per example, prompt tokens, hardware, full config, demo IDs).

## What each experiment answers

| file | question | held fixed |
|---|---|---|
| exp1 | framing; instruction wording | zero-shot |
| exp2 | number of demos k = 0, 1, 2, 4, 8 | logprob; 3 different balanced demo sets per k |
| exp3 | order of demos | the same 4 demos; 5 shuffles + all-positive-last / all-negative-last |
| exp4 | choice of demos | k = 4; unbalanced random sets, TF-IDF nearest neighbours per review |
| exp5 | sampling: greedy vs temperature 0.5/1.0/1.5, top-p 0.5/0.9, Qwen's own defaults | zero-shot generation, 3 seeds each |
| exp6 | review length cap: 128 / 256 / 450 tokens / no truncation | zero-shot logprob |

Every logprob run with a fixed demo set also reports **contextual calibration** (Zhao et al., 2021): the label
probabilities for content-free reviews ("N/A", "", "[MASK]") estimate the prompt's built-in bias, and each
prediction is divided by it. `metrics.json` has `calibrated` and `content_free_p_positive` (0.5 = no bias).
Why each setting was chosen: `DECISIONS.md`.

Notes
- Demos come only from the train split, and only from reviews of at most 120 words, so 8-shot prompts stay affordable.
- Reviews are cut to their first 450 tokens, close to the 512-token cap used in fine-tuning.
- Qwen's `generation_config` sets temperature 0.7, top-p 0.8, top-k 20 and repetition penalty 1.1.
  `src/model.py` clears the first three for greedy decoding, but the repetition penalty of 1.1 still applies there.
  Here every generation parameter is set explicitly (default: greedy, repetition penalty 1.0).
- Another model family of similar size, e.g. `--set model=HuggingFaceTB/SmolLM2-1.7B-Instruct revision=null`.
