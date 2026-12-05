#!/usr/bin/env bash
# Runs every prompting ablation (exp1-6) on the fixed 500-review validation subset, then the summary table.
# Safe to re-run: finished runs are skipped, so an interrupted night can be resumed.
# caffeinate keeps the Mac awake while this runs; keep the charger plugged in.
# Usage:  bash ~/nlp1-project3/run_prompting_experiments.sh
set -euo pipefail
cd "$(dirname "$0")"
mkdir -p logs results/prompting
set +u; source "$(conda info --base)/etc/profile.d/conda.sh"; conda activate nlp3; set -u
export IMDB_DATA_DIR="$PWD/data" HF_HUB_OFFLINE=1
log="logs/experiments-$(date +%Y%m%d-%H%M%S).log"
caffeinate -i -w $$ &
# cheapest and most important first
for exp in exp1_framing_instruction exp6_truncation exp2_shots exp3_order exp4_selection exp5_sampling; do
  echo "===== $exp  $(date)" | tee -a "$log"
  python -m src.prompting --variants "configs/prompting/$exp.yaml" --output "results/prompting/${exp%%_*}" 2>&1 | tee -a "$log"
done
python -m src.prompting_summary results/prompting --csv results/prompting/summary.csv 2>&1 | tee -a "$log"
echo "===== ALL DONE  $(date)" | tee -a "$log"
