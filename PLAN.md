# Experiment plan

## Agree on the comparison first

Both teammates pin one exact base model, use identical validation and held-out
row IDs, and agree on the label parser, main metric (macro-F1), accuracy, invalid
output reporting, prompt framing and review length policy. Keep fine-tuning and
prompting experiments separate; a shared base controls for model differences.
The assignment notebook also asks for domain shift and sensitivity to
paraphrasing. Keep uncertainty, computational cost, and comparison to older
classifiers visible in the final write-up.

## Sequential runs, not a grid

1. **Check the setup.** Run the tiny overfit check and the eight-review actual
   model smoke. Inspect target boundaries, original and truncated review
   examples, adapter for save/reload, and invalid generated responses.
2. **Baseline.** 2,000 examples, rank 8, alpha 16, dropout .05, LR 1e-4,
   2 epochs, cap 512 tokens, seed 42. Record macro-F1, accuracy, loss,
   invalid rate, truncation, train time, inference time and device memory.
3. **Learning rate.** Keep everything else fixed; try 1e-5 and 2e-4. Keep
   the simplest reliable winner, looking at lift versus estimated uncertainty
   and at loss curves, not just one best number.
4. **Rank.** Compare 4, 8, 16, 32 at the chosen learning rate. Hold
   alpha/rank at 2 (alpha 8/16/32/64) so rank is not confounded by scaling.
   Report adapter parameters, memory and runtime along with validation metrics.
5. **Data scale and convergence.** Compare nested 500, 2,000 and 10,000
   training subsets with the same subset seed. File IDs and actual examples
   per epoch are recorded. With a fixed epoch count, more data also means
   more optimizer steps: call this out. If necessary, compare 1/2/3 epochs
   or plot per-epoch losses before committing to another sweep.
6. **Repeat and lock.** Rerun the baseline and selected setup at seeds 42,
   43, 44; keep the data subset fixed and report mean and spread of the
   validation metrics. If you also vary data sampling, label that explicitly.
   Freeze the decision, then evaluate held-out test once per prespecified seed.

For any variation copy a small YAML with `base: ../baseline.yaml` into
`configs/experiments/`, override only the intended keys, and set a unique
output. Reuse an existing baseline if its resolved configuration matches.
Prefer the smallest configuration that holds up under repeated tests.

## Compare and stress-test

- Reuse Project 1's TF-IDF/logistic or SVM and Project 2's mean-pooled fastText
  logistic and LSTM where predictions truly share the held-out IDs. Mark
  validation-only results as validation; never compare them directly with
  final held-out F1. For paired systems use bootstrap over the same examples,
  and for the LoRA seed comparison report between-seed spread separately.
- Evaluate the same frozen methods on teammate-provided labeled out-of-domain
  reviews and paraphrases. Check paraphrase labels for actual sentiment
  preservation; report sample size, accuracy, macro-F1, invalid outputs and
  original-to-paraphrase prediction flips. Add one simple perturbation such as
  common typos, and exclude any transformations that alter the meaning.
- Measure one environment consistently for time and memory, documenting
  hardware, precision, input lengths, and number of examples/tokens. Separate
  model initialization from training, and separate inference cost from fitting.
