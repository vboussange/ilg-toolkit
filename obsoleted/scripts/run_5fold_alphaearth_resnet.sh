#!/usr/bin/env bash
#SBATCH --job-name=ilg-ae-rn
#SBATCH --partition=gpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=48G
#SBATCH --gres=gpu:1
#SBATCH --time=04:00:00
#SBATCH --array=0-1
#SBATCH --output=/scratch/izar/adelfio/ilg-toolkit/results/logs/slurm_ae_rn_%A_%a.out
#SBATCH --error=/scratch/izar/adelfio/ilg-toolkit/results/logs/slurm_ae_rn_%A_%a.err

set -euo pipefail

cd /scratch/izar/adelfio/ilg-toolkit
mkdir -p results/logs
export UV_LINK_MODE=copy
export XLA_PYTHON_CLIENT_PREALLOCATE=false

# 5-fold population-holdout (ResNet9 multi-region complete pooling su AlphaEarth, weight_decay=1e-2, 600 steps):
#   0: Wade    | ResNet9 | AlphaEarth | 5fold | multi | no-grounded
#   1: Antunes | ResNet9 | AlphaEarth | 5fold | multi | no-grounded
EXPERIMENTS=(
  "--dataset wade    --model resnet --features alphaearth --split 5fold --pooling multi --no-grounded --no-sat-head --steps 600 --eval-every 20 --patch-microbatch-size 256 --weight-decay 1e-2 --output-dir results/5fold_wade_resnet_multi_alphaearth_wd1e-2_s600"
  "--dataset antunes --model resnet --features alphaearth --split 5fold --pooling multi --no-grounded --no-sat-head --steps 600 --eval-every 20 --patch-microbatch-size 256 --weight-decay 1e-2 --output-dir results/5fold_antunes_resnet_multi_alphaearth_wd1e-2_s600"
)

if [[ -z "${SLURM_ARRAY_TASK_ID:-}" ]]; then
  if command -v sbatch >/dev/null 2>&1 && [[ -z "${SLURM_JOB_ID:-}" ]]; then
    echo "Sottometto i 2 esperimenti 5-fold ResNet9 su AlphaEarth a SLURM..."
    sbatch "$0"
    echo "Controlla lo stato con: squeue -u $USER"
    exit 0
  else
    for idx in 0 1; do
      echo "=== Avvio esperimento 5-fold AlphaEarth ResNet9 [$idx]: ${EXPERIMENTS[$idx]} ==="
      uv run --no-sync python loop_wade.py ${EXPERIMENTS[$idx]}
    done
    exit 0
  fi
fi

TASK_ID="${SLURM_ARRAY_TASK_ID}"
ARGS="${EXPERIMENTS[$TASK_ID]}"
echo "=== SLURM 5-Fold AE ResNet9 Task ${TASK_ID} su $(hostname) | Args: ${ARGS} ==="
uv run --no-sync python loop_wade.py ${ARGS}
