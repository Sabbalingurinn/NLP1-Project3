# NLP1 Project 3 — prompting, robustness and mitigations (Kilian)

Teammate's LoRA code is in the same repository (`src/train.py`, `src/model.py`, `configs/experiments/`, `reports/`).
Everything below is the prompting track and the shared Parts 3–5 work. Data and model weights are not included
(download with `run_prompting_setup.sh`).

| Path | What it is |
|---|---|
| `PROMPTING.md` | How to run the prompting experiments, what each experiment answers |
| `DECISIONS.md` | Why each setting was chosen: tested / literature / constraint, with references |
| `src/prompting.py` | Zero-/few-shot prompting: generate, multiple-choice, log-prob scoring; calibration; batching |
| `src/prompting_summary.py` | Collects all runs into one table (mean ± sd over seeds) |
| `src/select_final.py` | Fixed rule that froze the final configuration before the test run |
| `src/selective.py` | Part 5: abstain-when-unsure analysis (thresholds from validation, applied to test) |
| `src/distractor.py` | Part 4c stress test generator (misleading ending, injection) |
| `tests/test_prompting.py` | Offline tests with a tiny random model |
| `configs/prompting/` | Base settings, the six ablation files, `final_choice.txt` (frozen setting) |
| `run_*.sh` | One-command scripts: setup, all ablations, final GPU run, robustness sets |
| `results/prompting/exp1`–`exp6` | 57 ablation runs (500 validation reviews): metrics + predictions per run |
| `results/prompting/summary.csv` | All ablation runs in one table |
| `results/prompting/final-val`, `final-test` | Frozen setting on full validation and held-out test (RTX 4090) |
| `results/prompting/robust-*` | Robustness: IMDb pilot (typos, paraphrases), GoEmotions, misleading-ending stress test |
| `results/selective/` | Part 5 numbers and figure |
| `robustness/distractor/` | Stress-test inputs (500 test reviews × 4 conditions) and metadata |
| `robustness/DATA_QUALITY_REVIEW.md` | Manual check of the paraphrases and GoEmotions labels |
| `slides/` | 5-slide Beamer deck (prompting vs. LoRA), PDF and source |
| `logs/` | Run logs |

Key numbers: test macro-F1 94.42% (validation 94.22%); GoEmotions 72.68% → 78.93% with contextual
calibration; injection attack 95.0% → 66.0% accuracy; abstaining on the least confident 16% of test reviews
raises accuracy from 94.4% to 98.2%.
