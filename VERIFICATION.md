# Setup verification | 4 December 2026

- Two downloaded course notebooks were checked for requirements: Project 3
  assignment and Tutorial 3. No files in Projects 1 or 2 were edited.
- The two original Parquet hashes match. The source fingerprint matches
  Project 1. The reconstructed split IDs and order match the earlier
  split algorithm; counts are 34,707 train / 7,437 validation / 7,438 held out.
- Four unit tests passed: split identity and nested subsets, invalid-label
  metrics, the real Qwen chat template and masked padding, and toy LoRA
  gradients / two-example overfit / saved adapter logits.
- The offline CLI trained a tiny random Qwen model on eight training rows,
  wrote validation output, then reloaded the adapter to evaluate an external
  JSONL example. This is a pipeline check, not an experiment result.
- The actual pinned Qwen2.5-1.5B-Instruct was downloaded and tested locally
  on the M5 Pro via PyTorch MPS. Eight train / four validation rows, one
  epoch, 128-token cap. The run trained 1,089,536 out of 1,544,803,840
  parameters. Reloading the adapter reproduced the validation predictions
  byte for byte. See `results/qwen-actual-smoke/` and
  `results/qwen-actual-smoke-reload/`. The smoke did not evaluate held-out test.
- The Slurm script passed shell syntax checks. No full baseline, robustness
  campaign, or Snellius job was run. Snellius account/queue access and CUDA
  performance are still unverified.
