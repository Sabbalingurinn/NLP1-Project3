#!/usr/bin/env bash
# Runs the frozen final prompting configuration on a robustness folder (original.jsonl + variants).
# Usage: bash run_robustness.sh robustness/distractor
#        bash run_robustness.sh robustness/imdb-pilot
#        bash run_robustness.sh robustness/goemotions-pilot      (single file: goemotions.jsonl)
set -euo pipefail
cd "$(dirname "$0")"
DIR=${1:?robustness folder}
NAME=$(basename "$DIR")
set +u; source "$(conda info --base)/etc/profile.d/conda.sh"; conda activate nlp3; set -u
export IMDB_DATA_DIR="$PWD/data" HF_HUB_OFFLINE=1
mkdir -p logs
caffeinate -i -w $$ &
SET=$(cat configs/prompting/final_choice.txt)
if [[ -f "$DIR/original.jsonl" ]]; then
  python -m src.prompting --robustness-dir "$DIR" --output "results/prompting/robust-$NAME" --set $SET 2>&1 | tee "logs/robust-$NAME.log"
else
  for f in "$DIR"/*.jsonl; do
    python -m src.prompting --data "$f" --output "results/prompting/robust-$NAME-$(basename "$f" .jsonl)" --set $SET 2>&1 | tee -a "logs/robust-$NAME.log"
  done
fi
echo "== DONE $NAME"
