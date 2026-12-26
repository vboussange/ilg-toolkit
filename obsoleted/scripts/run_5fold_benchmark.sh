#!/usr/bin/env bash
#SBATCH --job-name=ilg-5fold
#SBATCH --partition=gpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --gres=gpu:1
#SBATCH --time=03:00:00
#SBATCH --array=0-3
#SBATCH --output=/scratch/izar/adelfio/ilg-toolkit/results/logs/slurm_5fold_%A_%a.out
#SBATCH --error=/scratch/izar/adelfio/ilg-toolkit/results/logs/slurm_5fold_%A_%a.err

set -euo pipefail

cd /scratch/izar/adelfio/ilg-toolkit
mkdir -p results/logs
export UV_LINK_MODE=copy
export XLA_PYTHON_CLIENT_PREALLOCATE=false

# 5-fold population-holdout benchmark (ResNet9 multi-region complete pooling):
#   0: Wade    | ResNet9 | 5fold | multi | no-grounded
#   1: Wade    | ResNet9 | 5fold | multi | grounded
#   2: Antunes | ResNet9 | 5fold | multi | no-grounded
#   3: Antunes | ResNet9 | 5fold | multi | grounded
EXPERIMENTS=(
  "--dataset wade    --model resnet    --split 5fold --pooling multi --no-grounded --steps 300 --eval-every 15 --patch-microbatch-size 256 --gamma-lr 0.02"
  "--dataset wade    --model resnet    --split 5fold --pooling multi --grounded    --steps 300 --eval-every 15 --patch-microbatch-size 256 --gamma-lr 0.02"
  "--dataset antunes --model resnet    --split 5fold --pooling multi --no-grounded --steps 300 --eval-every 15 --patch-microbatch-size 256 --gamma-lr 0.02"
  "--dataset antunes --model resnet    --split 5fold --pooling multi --grounded    --steps 300 --eval-every 15 --patch-microbatch-size 256 --gamma-lr 0.02"
)

if [[ -z "${SLURM_ARRAY_TASK_ID:-}" ]]; then
  if command -v sbatch >/dev/null 2>&1 && [[ -z "${SLURM_JOB_ID:-}" ]]; then
    echo "Sottometto i 4 esperimenti 5-fold ResNet9 (multi-pooling) in parallelo a SLURM..."
    sbatch "$0"
    echo "Controlla lo stato con: squeue -u $USER"
    exit 0
  else
    for idx in 0 1 2 3; do
      echo "=== Avvio esperimento 5-fold [$idx]: ${EXPERIMENTS[$idx]} ==="
      uv run --no-sync python loop_wade.py ${EXPERIMENTS[$idx]}
    done
    exit 0
  fi
fi

TASK_ID="${SLURM_ARRAY_TASK_ID}"
ARGS="${EXPERIMENTS[$TASK_ID]}"
echo "=== SLURM 5-Fold Task ${TASK_ID} su $(hostname) | Args: ${ARGS} ==="
uv run --no-sync python loop_wade.py ${ARGS}
