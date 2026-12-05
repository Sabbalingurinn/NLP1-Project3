#!/usr/bin/env bash
# One command on the Mac: environment, IMDb data, offline tests, 20-review smoke run.
# Usage (from anywhere):  bash ~/nlp1-project3/run_prompting_setup.sh
set -euo pipefail
cd "$(dirname "$0")"
mkdir -p logs data results
exec > >(tee "logs/setup-$(date +%Y%m%d-%H%M%S).log") 2>&1

ENV=nlp3
set +u  # conda activation scripts use unset variables
source "$(conda info --base)/etc/profile.d/conda.sh"
if ! conda env list | grep -q "^$ENV "; then
  echo "== creating conda env $ENV (Python 3.12)"
  conda create -n "$ENV" -c conda-forge --override-channels python=3.12 -y
fi
conda activate "$ENV"
set -u
echo "== python: $(python --version)"
echo "== installing requirements"
pip install -q -r requirements.txt

echo "== IMDb data"
revision=d05f0155defa7991dad75bc68c5ccb6774b1fdc5
for part in train test; do
  if [[ ! -f "data/$part.parquet" ]]; then
    curl -fL --retry 3 "https://huggingface.co/datasets/mteb/imdb/resolve/$revision/data/${part}-00000-of-00001.parquet" \
      -o "data/$part.parquet"
  fi
done
export IMDB_DATA_DIR="$PWD/data"
export HF_HUB_OFFLINE=1  # model is already in the local cache; skip slow network checks

echo "== offline tests (tiny random model)"
python -m unittest tests.test_prompting

echo "== smoke run: real Qwen2.5-1.5B-Instruct, 20 validation reviews (first time downloads ~3 GB)"
python -m src.prompting --output "results/prompting/smoke-$(date +%H%M%S)" --set eval_size=20
echo "== DONE"
