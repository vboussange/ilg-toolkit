#!/usr/bin/env bash
#SBATCH --job-name=ilg-ae-ll
#SBATCH --partition=gpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --gres=gpu:1
#SBATCH --time=02:00:00
#SBATCH --array=0-1
#SBATCH --output=/scratch/izar/adelfio/ilg-toolkit/results/logs/slurm_ae_ll_%A_%a.out
#SBATCH --error=/scratch/izar/adelfio/ilg-toolkit/results/logs/slurm_ae_ll_%A_%a.err

set -euo pipefail

cd /scratch/izar/adelfio/ilg-toolkit
mkdir -p results/logs
export UV_LINK_MODE=copy
export XLA_PYTHON_CLIENT_PREALLOCATE=false

# Baseline Log-Linear LOPO su AlphaEarth (2021, 64 canali, sigma=1.5, senza sat_head):
#   0: Wade    (5 regioni)
#   1: Antunes (9 regioni)
EXPERIMENTS=(
  "--dataset wade    --model loglinear --features alphaearth --split lopo --pooling single --no-grounded --no-sat-head --coeff-prior-sd 3.0"
  "--dataset antunes --model loglinear --features alphaearth --split lopo --pooling single --no-grounded --no-sat-head --coeff-prior-sd 1.5"
)

if [[ -z "${SLURM_ARRAY_TASK_ID:-}" ]]; then
  if command -v sbatch >/dev/null 2>&1 && [[ -z "${SLURM_JOB_ID:-}" ]]; then
    echo "Sottometto i 2 esperimenti baseline AlphaEarth Log-Linear LOPO a SLURM..."
    sbatch "$0"
    echo "Controlla lo stato con: squeue -u $USER"
    exit 0
  else
    for idx in "${!EXPERIMENTS[@]}"; do
      echo "=== Avvio esperimento [$idx]: ${EXPERIMENTS[$idx]} ==="
      uv run --no-sync python loop_wade.py ${EXPERIMENTS[$idx]}
    done
    exit 0
  fi
fi

TASK_ID="${SLURM_ARRAY_TASK_ID}"
ARGS="${EXPERIMENTS[$TASK_ID]}"
echo "=== SLURM AlphaEarth Log-Linear Task ${TASK_ID} su $(hostname) | Args: ${ARGS} ==="
uv run --no-sync python loop_wade.py ${ARGS}
