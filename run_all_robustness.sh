#!/usr/bin/env bash
# Runs the teammate's robustness sets with the frozen prompting configuration (a few minutes).
set -euo pipefail
cd "$(dirname "$0")"
bash run_robustness.sh robustness/imdb-pilot
bash run_robustness.sh robustness/goemotions-pilot
echo "== ALL ROBUSTNESS DONE"
