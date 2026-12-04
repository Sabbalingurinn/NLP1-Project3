#!/bin/bash
#SBATCH --job-name=imdb-lora
#SBATCH --partition=gpu_a100
#SBATCH --gpus=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --time=02:00:00
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?Submit from the project root}"
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-4}"
export HF_HOME="${HF_HOME:-${TMPDIR:-$HOME/.cache}/huggingface}"
: "${IMDB_DATA_DIR:?Set to the directory containing the two pinned Project 2 Parquets}"
.venv/bin/python -m src.train --config "${1:-configs/smoke_test.yaml}" --device cuda --data-dir "$IMDB_DATA_DIR" --output "results/slurm-${SLURM_JOB_ID}"
