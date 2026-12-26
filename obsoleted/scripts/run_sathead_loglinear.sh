#!/usr/bin/env bash
#SBATCH --job-name=ilg-sathead
#SBATCH --partition=gpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --gres=gpu:1
#SBATCH --time=02:00:00
#SBATCH --array=0-3
#SBATCH --output=/scratch/izar/adelfio/ilg-toolkit/results/logs/slurm_sathead_%A_%a.out
#SBATCH --error=/scratch/izar/adelfio/ilg-toolkit/results/logs/slurm_sathead_%A_%a.err

set -euo pipefail

cd /scratch/izar/adelfio/ilg-toolkit
mkdir -p results/logs
export UV_LINK_MODE=copy
export XLA_PYTHON_CLIENT_PREALLOCATE=false

# Esperimenti LOPO Log-Linear con saturation head normalizzata su R_mean e regolarizzazione su beta più debole
# (senza sovrascrivere i run già completati a sb=1.0):
# Default (--array=0-3): sigma_beta = 3.0 -> salva in *_sathead_{exp,rational}_sb3*
#   0: Wade    (sigma_w = 3.0) | --sat-head-type exp      --sat-beta-prior-sd 3.0
#   1: Wade    (sigma_w = 3.0) | --sat-head-type rational --sat-beta-prior-sd 3.0
#   2: Antunes (sigma_w = 1.5) | --sat-head-type exp      --sat-beta-prior-sd 3.0
#   3: Antunes (sigma_w = 1.5) | --sat-head-type rational --sat-beta-prior-sd 3.0
#
# Opzionale (`sbatch --array=0-7 run_sathead_loglinear.sh` o `--array=4-7`): sigma_beta = 5.0 -> *_sb5*
#   4: Wade    (sigma_w = 3.0) | --sat-head-type exp      --sat-beta-prior-sd 5.0
#   5: Wade    (sigma_w = 3.0) | --sat-head-type rational --sat-beta-prior-sd 5.0
#   6: Antunes (sigma_w = 1.5) | --sat-head-type exp      --sat-beta-prior-sd 5.0
#   7: Antunes (sigma_w = 1.5) | --sat-head-type rational --sat-beta-prior-sd 5.0
EXPERIMENTS=(
  "--dataset wade    --model loglinear --split lopo --pooling single --no-grounded --coeff-prior-sd 3.0 --sat-head --sat-head-type exp      --sat-beta-prior-sd 3.0"
  "--dataset wade    --model loglinear --split lopo --pooling single --no-grounded --coeff-prior-sd 3.0 --sat-head --sat-head-type rational --sat-beta-prior-sd 3.0"
  "--dataset antunes --model loglinear --split lopo --pooling single --no-grounded --coeff-prior-sd 1.5 --sat-head --sat-head-type exp      --sat-beta-prior-sd 3.0"
  "--dataset antunes --model loglinear --split lopo --pooling single --no-grounded --coeff-prior-sd 1.5 --sat-head --sat-head-type rational --sat-beta-prior-sd 3.0"
  "--dataset wade    --model loglinear --split lopo --pooling single --no-grounded --coeff-prior-sd 3.0 --sat-head --sat-head-type exp      --sat-beta-prior-sd 5.0"
  "--dataset wade    --model loglinear --split lopo --pooling single --no-grounded --coeff-prior-sd 3.0 --sat-head --sat-head-type rational --sat-beta-prior-sd 5.0"
  "--dataset antunes --model loglinear --split lopo --pooling single --no-grounded --coeff-prior-sd 1.5 --sat-head --sat-head-type exp      --sat-beta-prior-sd 5.0"
  "--dataset antunes --model loglinear --split lopo --pooling single --no-grounded --coeff-prior-sd 1.5 --sat-head --sat-head-type rational --sat-beta-prior-sd 5.0"
)

if [[ -z "${SLURM_ARRAY_TASK_ID:-}" ]]; then
  if command -v sbatch >/dev/null 2>&1 && [[ -z "${SLURM_JOB_ID:-}" ]]; then
    echo "Sottometto i 4 esperimenti Log-Linear sathead con sigma_beta=3.0 a SLURM..."
    sbatch "$0"
    echo "Controlla lo stato con: squeue -u $USER"
    echo "Per includere anche sigma_beta=5.0: sbatch --array=0-7 $0"
    exit 0
  else
    for idx in 0 1 2 3; do
      echo "=== Avvio esperimento [$idx]: ${EXPERIMENTS[$idx]} ==="
      uv run --no-sync python loop_wade.py ${EXPERIMENTS[$idx]}
    done
    exit 0
  fi
fi

TASK_ID="${SLURM_ARRAY_TASK_ID}"
ARGS="${EXPERIMENTS[$TASK_ID]}"
echo "=== SLURM SatHead Task ${TASK_ID} su $(hostname) | Args: ${ARGS} ==="
uv run --no-sync python loop_wade.py ${ARGS}
