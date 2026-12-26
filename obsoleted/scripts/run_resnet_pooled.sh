#!/usr/bin/env bash
#SBATCH --job-name=ilg-lopo-pooled
#SBATCH --partition=gpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=48G
#SBATCH --gres=gpu:1
#SBATCH --time=12:00:00
#SBATCH --array=0-3
#SBATCH --output=/scratch/izar/adelfio/ilg-toolkit/results/logs/slurm_pooled_%A_%a.out
#SBATCH --error=/scratch/izar/adelfio/ilg-toolkit/results/logs/slurm_pooled_%A_%a.err

set -euo pipefail

cd /scratch/izar/adelfio/ilg-toolkit
mkdir -p results/logs
export UV_LINK_MODE=copy
export XLA_PYTHON_CLIENT_PREALLOCATE=false

# Le 4 configurazioni di ResNet9 in multi-region complete pooling:
#   0: Wade    | ResNet9 | multi | standard (no-grounded) -> results/wade_resnet_multi/
#   1: Wade    | ResNet9 | multi | grounded (L + gamma * I) -> results/wade_resnet_multi_grounded/
#   2: Antunes | ResNet9 | multi | standard (no-grounded) -> results/antunes_resnet_multi/
#   3: Antunes | ResNet9 | multi | grounded (L + gamma * I) -> results/antunes_resnet_multi_grounded/
EXPERIMENTS=(
  "--dataset wade    --model resnet --pooling multi --no-grounded --steps 300 --patch-microbatch-size 64"
  "--dataset wade    --model resnet --pooling multi --grounded    --steps 300 --patch-microbatch-size 64"
  "--dataset antunes --model resnet --pooling multi --no-grounded --steps 300 --patch-microbatch-size 64"
  "--dataset antunes --model resnet --pooling multi --grounded    --steps 300 --patch-microbatch-size 64"
)

TASK_ID="${SLURM_ARRAY_TASK_ID:?Questo script va lanciato con sbatch}"
ARGS="${EXPERIMENTS[$TASK_ID]}"

echo "=== SLURM Pooled Task ${TASK_ID} su $(hostname) | Args: ${ARGS} ==="
uv run --no-sync python loop_wade.py ${ARGS}
