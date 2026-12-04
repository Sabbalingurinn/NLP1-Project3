# NLP1 Project 3 | IMDb LoRA fine-tuning

This folder covers fine-tuning only. The zero/few-shot pipelines are your
teammate's work. Coordinate on the exact model and revision, evaluation labels,
and shared row IDs before collecting results. The provisional base is
[Qwen2.5-1.5B-Instruct](https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct), pinned in
`configs/baseline.yaml`. The tutorial uses 0.5B and 3B examples; 1.5B is a practical
middle ground, not a claim of better IMDb accuracy. Start with the same base as
your teammate; do not compare a tuned 1.5B model with a zero-shot 0.5B model
without identifying the model-size confound.

## Start here

From this project root on your Mac:

```bash
./scripts/setup.sh                                     # already installed here
.venv/bin/python -m unittest discover -s tests -v
.venv/bin/python -m src.inspect_examples --config configs/smoke_test.yaml
PYTHONPATH=. .venv/bin/python tests/smoke_cli.py
.venv/bin/python -m src.train --config configs/smoke_test.yaml --output results/my-smoke
.venv/bin/python -m src.train --config configs/baseline.yaml --output results/baseline-42
```

The smoke script under tests is offline and uses a tiny **random** Qwen model. The
configuration-based smoke uses the actual 1.5B model for 8 train/4 validation
examples. Neither smoke produces results for the blog. New output folders are
required so you never overwrite earlier results. First use may download about
3.1 GB of weights. The full baseline is heavier, including generation for the
entire validation split. Do not start it merely to check installation.

Data are read from two pinned Project 2 Parquet inputs; they are not shipped.
Use the commands below, or pass `--data-dir /path/to/data` to reuse existing inputs.
The original published splits were pooled and re-stratified 70/15/15 with
seed 42 for Projects 1–2. Here the earlier train, validation and held-out
membership and row order are preserved: 34,707 / 7,437 / 7,438.
This is not the standard IMDb benchmark test. The byte and row-ID hashes are
checked automatically. Do not select settings on the held-out split.

### Restore the exact input files

These commands fetch the published, pinned [MTEB IMDb dataset](https://huggingface.co/datasets/mteb/imdb) separately. Neither the dataset nor any trained weights are stored in this repository.

```bash
revision=d05f0155defa7991dad75bc68c5ccb6774b1fdc5
for part in train test; do
  curl -fL --retry 3 "https://huggingface.co/datasets/mteb/imdb/resolve/$revision/data/${part}-00000-of-00001.parquet" \
    -o "data/$part.parquet"
done
export IMDB_DATA_DIR="$PWD/data"
```

Set `IMDB_DATA_DIR` before running the verification tests. Follow course rules for any academic reuse; this repo has no course-provided notebooks or handouts.

## What happens in a training step?

1. The input is a system instruction, the review, and the assistant header in
   Qwen's chat template. For supervision we append the correct answer and the
   assistant stop token. Raw review text is used (except reserved chat markers
   and truncation). Long reviews keep a prefix; truncation is logged.
2. The causal model predicts each next token. A label of `-100` ignores a
   position in cross-entropy, so the review and padding condition the prediction
   but are not answers the model is trained to reproduce. The loss is measured
   on the assistant label and stop token.
3. LoRA represents a small change to a frozen attention matrix as a product of
   two thin trainable matrices. Only those adapters receive gradients; the model
   still uses its frozen weights in forward passes. We start with the query and
   value projections, rank 8 and scaling alpha/rank = 2.
4. Instead of making a big batch in memory, accumulate gradients across eight
   one-review microbatches. Weight by supervised-token count, then take one AdamW
   step. The initial 512-token cap, 2,000 reviews, two epochs and learning rate
   1e-4 are starting points, not experimentally selected values.
5. For evaluation we remove the answer, generate greedily, and accept only a
   normalized exact label. Unrecognized outputs count against accuracy and F1
   and appear in a separate confusion-matrix column. We retain raw generations.

`src/dataset.py` reconstructs splits, `src/inference.py` builds prompts and
predicts, `src/model.py` loads Qwen and LoRA, `src/train.py` trains and saves,
and `src/evaluate.py` scores the adapter on validation, test, or external data.
Each training result includes the resolved config, split metadata, per-epoch
loss, validation predictions/metrics, adapter, token counts, times, parameter
counts and device/memory information. CUDA peak allocated and CPU peak RSS
measure different things; MPS reports current/driver allocation, not true GPU peak.

## After you lock the settings

```bash
.venv/bin/python -m src.evaluate --config configs/baseline.yaml \
  --adapter results/baseline-42/adapter --split test --output results/final-test

.venv/bin/python -m src.evaluate --config configs/baseline.yaml \
  --adapter results/baseline-42/adapter --data data/robustness.jsonl \
  --output results/robustness
```

External data accept JSONL or Parquet with `id`, `text`, and `label` (0/1
or Negative/Positive). Reuse original IDs for paired paraphrase comparisons.
The evaluation loads the saved model/revision automatically. Use `--device auto`
when moving adapters across hardware.

## Snellius (not submitted)

Transfer source/configs plus the two pinned Parquets, not the Mac virtual
environment. Build a Linux Python 3.12 environment according to your course's
modules and accessible CUDA wheel source. Stage the pinned model to the HF cache
in advance if compute nodes cannot fetch it. From the project root, set
`IMDB_DATA_DIR` and optionally `HF_HOME` to an accessible, prefilled path.
The course template uses `gpu_a100`; confirm your account/partition access.
See [SURF's Snellius documentation](https://servicedesk.surf.nl/wiki/pages/viewpage.action?pageId=30661828).

```bash
export IMDB_DATA_DIR="$PWD/data/imdb"
sbatch scripts/snellius/train.sbatch configs/smoke_test.yaml
# After checking the smoke and quota: sbatch scripts/snellius/train.sbatch configs/baseline.yaml
```

Use CPU for fixtures, MPS float32 for the local first pass when available,
and CUDA BF16 where supported. Full Snellius performance and quota are not
verified. `PLAN.md` is the proposed experiment order.

## Robustness and domain shift

See [the reproducibility notes](robustness/README.md) for the IMDb typo and
paraphrase pilot and the GoEmotions domain-shift pilot. [Aggregate run
metrics](reports/metrics.json) are included. Download inputs and rerun the
scripts locally to generate review viewers, predictions and trained adapters.
