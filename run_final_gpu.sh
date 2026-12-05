#!/usr/bin/env bash
# Final evaluation on a rented GPU (e.g. RunPod, RTX 4090): full validation + held-out test with the
# prompting configuration frozen in configs/prompting/final_choice.txt (chosen on the 500-review ablations).
# float32 like the Mac ablations, so scores are comparable; batching only changes speed.
# Usage on the pod:  unzip final-gpu-bundle.zip -d nlp1-project3 && cd nlp1-project3 && bash run_final_gpu.sh
set -euo pipefail
cd "$(dirname "$0")"
mkdir -p data logs results/prompting
exec > >(tee "logs/final-gpu-$(date +%Y%m%d-%H%M%S).log") 2>&1

echo "== GPU: $(nvidia-smi --query-gpu=name,memory.total --format=csv,noheader)"
pip install -q -r requirements.txt

revision=d05f0155defa7991dad75bc68c5ccb6774b1fdc5
for part in train test; do
  [[ -f "data/$part.parquet" ]] || curl -fL --retry 3 \
    "https://huggingface.co/datasets/mteb/imdb/resolve/$revision/data/${part}-00000-of-00001.parquet" -o "data/$part.parquet"
done
export IMDB_DATA_DIR="$PWD/data"
python -c "from huggingface_hub import snapshot_download; snapshot_download('Qwen/Qwen2.5-1.5B-Instruct', revision='989aa7980e4cf806f80c7fef2b1adb7bc71aa306')"
export HF_HUB_OFFLINE=1

SET=$(cat configs/prompting/final_choice.txt)
echo "== frozen configuration: $SET"
python -m unittest tests.test_prompting
python -m src.prompting --device cuda --output results/prompting/final-val \
  --set precision=float32 batch_tokens=16384 eval_size=null $SET
python -m src.prompting --device cuda --split test --output results/prompting/final-test \
  --set precision=float32 batch_tokens=16384 $SET
tar czf final-results.tgz results/prompting/final-val results/prompting/final-test logs
echo "== DONE: download final-results.tgz, then STOP the pod"
