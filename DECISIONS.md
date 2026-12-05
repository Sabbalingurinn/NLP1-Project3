# Why each setting? (prompting, Part 1)

Every choice has one of three kinds of support, and the report should say which:

- **A. Tested**: we compared alternatives ourselves (strongest).
- **B. Literature**: prior work did or showed this; we cite it.
- **C. Practical constraint**: chosen for compute or comparability; we state it and how it could bias results.

Ablations use a fixed, class-balanced 500-review validation subset. Every run reports bootstrap 95% CIs;
settings that involve randomness (which demos, sampling) are repeated over 3 seeds and reported as mean ± sd.
The held-out test split is used once, for the frozen final configuration.

## 1. Decided by experiment (A), motivated by prior work (B)

| Decision | How we compare (config) | Motivation / prior work |
|---|---|---|
| **How classification becomes a prompt**: generate a label vs. multiple choice vs. compare label log-probabilities | exp1: all three, zero-shot | Log-probability scoring can suffer from *surface form competition*: probability is split across different strings with the same meaning (Holtzman et al., 2021, EMNLP). Multiple-choice prompting needs the model to bind options to letters, which smaller models do poorly (Robinson & Wingate, 2023, ICLR) |
| **Option order in multiple choice** | exp1: A/B swapped (`mcq_order` NP vs PN) | LLMs favour particular option positions/letters (Zheng et al., 2024, ICLR, *Large Language Models Are Not Robust Multiple Choice Selectors*) |
| **Instruction wording** | exp1: 4 instructions (baseline = the fine-tuning prompt, minimal, detailed, role) | Small formatting/wording changes can shift accuracy substantially (Sclar et al., 2024, ICLR); models may not use the meaning of instructions as expected (Webson & Pavlick, 2022, NAACL) |
| **Number of demonstrations** | exp2: k = 0, 1, 2, 4, 8; 3 balanced demo sets per k | In-context learning (Brown et al., 2020, NeurIPS) |
| **Order of demonstrations** | exp3: the same 4 demos, 5 shuffles + all-positive-last + all-negative-last | Order alone can move performance from near chance to near state of the art (Lu et al., 2022, ACL, *Fantastically Ordered Prompts*); recency and majority-label bias (Zhao et al., 2021, ICML, *Calibrate Before Use*) |
| **Choice of demonstrations** | exp4: unbalanced random sets vs. balanced (exp2) vs. per-review TF-IDF nearest neighbours | Semantically similar examples help (Liu et al., 2022, DeeLIO @ ACL, *What Makes Good In-Context Examples for GPT-3?*); the format and input distribution of demos matter more than whether their labels are correct (Min et al., 2022, EMNLP) |
| **Sampling parameters** | exp5: greedy vs. temperature 0.5/1.0/1.5, top-p 0.5/0.9, Qwen's own defaults; 3 seeds each | Nucleus sampling (Holtzman et al., 2020, ICLR). Hypothesis to test: with one correct answer, sampling only adds noise |
| **Review length cap** | exp6: 128 / 256 / 450 tokens / no truncation | Tests whether the cap shared with fine-tuning (constraint C) costs accuracy on long reviews |
| **Correcting the prompt's label bias** | every logprob run with fixed demos also reports contextual calibration | Content-free inputs ("N/A", "", "[MASK]") estimate the prompt's prior, which is divided out (Zhao et al., 2021). Free with logprob scoring; also a Part 5 candidate (no new data) |

## 2. Fixed settings (C), and how we account for them

| Setting | Reason | How it is handled |
|---|---|---|
| Model: Qwen2.5-1.5B-Instruct (pinned revision) | Same base as the LoRA runs, so prompting vs. fine-tuning is not confounded by model choice; fits a 16 GB Mac | Stated. Optional: a similar-size model of another family (e.g. SmolLM2-1.7B-Instruct) on the best configuration |
| Reviews cut to the first 450 tokens | Matches the 512-token fine-tuning cap | Tested in exp6 |
| Demos only from train reviews of ≤ 120 words | Keeps 8-shot prompts affordable | A bias: demos are shorter than typical test reviews; stated |
| exp2–4 use logprob scoring | Deterministic and always valid, so demo effects are not mixed with format errors | Justified by exp1 if logprob is the most stable framing |
| Ablations on 500 reviews, not 7,437 | Compute | Bootstrap CIs show the uncertainty; final configuration on the full validation and test splits |
| Repetition penalty 1.0 | A one-word answer needs no anti-repetition; the penalty also lowers label words that appear in the prompt | Qwen's default (1.1) included in exp5 |
| Greedy decoding by default | Deterministic, comparable with the fine-tuning evaluation | Tested in exp5 |

## 2b. How the final configuration is chosen

Fixed before the held-out test is touched (`src/select_final.py`): among the deterministic logprob runs
of exp1-4 and exp6, take the highest macro-F1 on the 500-review validation subset; within 0.001,
prefer fewer prompt tokens (cheaper). That configuration is then run once on the full validation
split and once on the held-out test split (rented RTX 4090, float32 like the Mac runs; batching
changes speed only, verified to give the same predictions).

## 3. Fine-tuning (teammate's part, from `README.md` / `PLAN.md`)

| Setting | Support |
|---|---|
| LoRA on query and value projections, rank 8, alpha/rank = 2 | B: the original LoRA setup adapts W_q and W_v and finds small ranks sufficient (Hu et al., 2022, ICLR). A: rank 4/8/16/32 compared with alpha/rank fixed so rank is not confounded with scaling |
| Learning rate 1e-4 start | A: 1e-5 / 1e-4 / 2e-4 compared |
| 2,000 training reviews | A: nested 500 / 2,000 / 10,000 subsets compared (more data also means more optimizer steps; stated) |
| Loss only on the answer tokens | Standard instruction-tuning practice: the review conditions the prediction but is not a target |
| Seeds 42/43/44 for the final settings | A: between-seed spread reported separately from bootstrap CIs |

## References

- Brown et al. (2020). Language Models are Few-Shot Learners. NeurIPS.
- Holtzman, Buys, Du, Forbes, Choi (2020). The Curious Case of Neural Text Degeneration. ICLR.
- Holtzman, West, Shwartz, Choi, Zettlemoyer (2021). Surface Form Competition: Why the Highest Probability Answer Isn't Always Right. EMNLP.
- Hu et al. (2022). LoRA: Low-Rank Adaptation of Large Language Models. ICLR.
- Liu et al. (2022). What Makes Good In-Context Examples for GPT-3? DeeLIO Workshop, ACL.
- Lu et al. (2022). Fantastically Ordered Prompts and Where to Find Them: Overcoming Few-Shot Prompt Order Sensitivity. ACL.
- Min et al. (2022). Rethinking the Role of Demonstrations: What Makes In-Context Learning Work? EMNLP.
- Robinson & Wingate (2023). Leveraging Large Language Models for Multiple Choice Question Answering. ICLR.
- Sclar et al. (2024). Quantifying Language Models' Sensitivity to Spurious Features in Prompt Design. ICLR.
- Webson & Pavlick (2022). Do Prompt-Based Models Really Understand the Meaning of Their Prompts? NAACL.
- Zhao, Wallace, Feng, Klein, Singh (2021). Calibrate Before Use: Improving Few-Shot Performance of Language Models. ICML.
- Zheng, Zhou, Meng, Zhou, Huang (2024). Large Language Models Are Not Robust Multiple Choice Selectors. ICLR.

Check venues and author lists against the papers before final submission.
