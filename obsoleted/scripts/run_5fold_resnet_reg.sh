#!/usr/bin/env bash
#SBATCH --job-name=ilg-rn-reg
#SBATCH --partition=gpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=48G
#SBATCH --gres=gpu:1
#SBATCH --time=03:00:00
#SBATCH --array=0-15
#SBATCH --output=/scratch/izar/adelfio/ilg-toolkit/results/logs/slurm_rn_reg_%A_%a.out
#SBATCH --error=/scratch/izar/adelfio/ilg-toolkit/results/logs/slurm_rn_reg_%A_%a.err

set -euo pipefail

cd /scratch/izar/adelfio/ilg-toolkit
mkdir -p results/logs results/resnet_reg_sweep
export UV_LINK_MODE=copy
export XLA_PYTHON_CLIENT_PREALLOCATE=false

# 5-fold multi-pooling (per specie) su ResNet9 con forte RidgePenalty e confronto widths (16-32-64 vs 64-128-256):
#   0..3:   wade    | geo
#   4..7:   wade    | alphaearth
#   8..11:  antunes | geo
#   12..15: antunes | alphaearth
EXPERIMENTS=(
  "--dataset wade    --model resnet --features geo        --split 5fold --pooling multi --pool-by species --steps 300 --eval-every 15 --patch-microbatch-size 256 --no-grounded --no-sat-head --resnet-channels 16 32 64  --resnet-prior-sd 0.25 --resnet-head-prior-sd 0.05 --output-dir results/resnet_reg_sweep/wade_geo_ch16_rsd0.25_hsd0.05"
  "--dataset wade    --model resnet --features geo        --split 5fold --pooling multi --pool-by species --steps 300 --eval-every 15 --patch-microbatch-size 256 --no-grounded --no-sat-head --resnet-channels 16 32 64  --resnet-prior-sd 0.5  --resnet-head-prior-sd 0.1  --output-dir results/resnet_reg_sweep/wade_geo_ch16_rsd0.5_hsd0.1"
  "--dataset wade    --model resnet --features geo        --split 5fold --pooling multi --pool-by species --steps 300 --eval-every 15 --patch-microbatch-size 256 --no-grounded --no-sat-head --resnet-channels 64 128 256 --resnet-prior-sd 0.15 --resnet-head-prior-sd 0.05 --output-dir results/resnet_reg_sweep/wade_geo_ch64_rsd0.15_hsd0.05"
  "--dataset wade    --model resnet --features geo        --split 5fold --pooling multi --pool-by species --steps 300 --eval-every 15 --patch-microbatch-size 256 --no-grounded --no-sat-head --resnet-channels 64 128 256 --resnet-prior-sd 0.3  --resnet-head-prior-sd 0.1  --output-dir results/resnet_reg_sweep/wade_geo_ch64_rsd0.3_hsd0.1"
  "--dataset wade    --model resnet --features alphaearth --split 5fold --pooling multi --pool-by species --steps 300 --eval-every 15 --patch-microbatch-size 256 --no-grounded --no-sat-head --resnet-channels 16 32 64  --resnet-prior-sd 0.25 --resnet-head-prior-sd 0.05 --output-dir results/resnet_reg_sweep/wade_ae_ch16_rsd0.25_hsd0.05"
  "--dataset wade    --model resnet --features alphaearth --split 5fold --pooling multi --pool-by species --steps 300 --eval-every 15 --patch-microbatch-size 256 --no-grounded --no-sat-head --resnet-channels 16 32 64  --resnet-prior-sd 0.5  --resnet-head-prior-sd 0.1  --output-dir results/resnet_reg_sweep/wade_ae_ch16_rsd0.5_hsd0.1"
  "--dataset wade    --model resnet --features alphaearth --split 5fold --pooling multi --pool-by species --steps 300 --eval-every 15 --patch-microbatch-size 256 --no-grounded --no-sat-head --resnet-channels 64 128 256 --resnet-prior-sd 0.15 --resnet-head-prior-sd 0.05 --output-dir results/resnet_reg_sweep/wade_ae_ch64_rsd0.15_hsd0.05"
  "--dataset wade    --model resnet --features alphaearth --split 5fold --pooling multi --pool-by species --steps 300 --eval-every 15 --patch-microbatch-size 256 --no-grounded --no-sat-head --resnet-channels 64 128 256 --resnet-prior-sd 0.3  --resnet-head-prior-sd 0.1  --output-dir results/resnet_reg_sweep/wade_ae_ch64_rsd0.3_hsd0.1"
  "--dataset antunes --model resnet --features geo        --split 5fold --pooling multi --pool-by species --steps 300 --eval-every 15 --patch-microbatch-size 256 --no-grounded --no-sat-head --resnet-channels 16 32 64  --resnet-prior-sd 0.25 --resnet-head-prior-sd 0.05 --output-dir results/resnet_reg_sweep/antunes_geo_ch16_rsd0.25_hsd0.05"
  "--dataset antunes --model resnet --features geo        --split 5fold --pooling multi --pool-by species --steps 300 --eval-every 15 --patch-microbatch-size 256 --no-grounded --no-sat-head --resnet-channels 16 32 64  --resnet-prior-sd 0.5  --resnet-head-prior-sd 0.1  --output-dir results/resnet_reg_sweep/antunes_geo_ch16_rsd0.5_hsd0.1"
  "--dataset antunes --model resnet --features geo        --split 5fold --pooling multi --pool-by species --steps 300 --eval-every 15 --patch-microbatch-size 256 --no-grounded --no-sat-head --resnet-channels 64 128 256 --resnet-prior-sd 0.15 --resnet-head-prior-sd 0.05 --output-dir results/resnet_reg_sweep/antunes_geo_ch64_rsd0.15_hsd0.05"
  "--dataset antunes --model resnet --features geo        --split 5fold --pooling multi --pool-by species --steps 300 --eval-every 15 --patch-microbatch-size 256 --no-grounded --no-sat-head --resnet-channels 64 128 256 --resnet-prior-sd 0.3  --resnet-head-prior-sd 0.1  --output-dir results/resnet_reg_sweep/antunes_geo_ch64_rsd0.3_hsd0.1"
  "--dataset antunes --model resnet --features alphaearth --split 5fold --pooling multi --pool-by species --steps 300 --eval-every 15 --patch-microbatch-size 256 --no-grounded --no-sat-head --resnet-channels 16 32 64  --resnet-prior-sd 0.25 --resnet-head-prior-sd 0.05 --output-dir results/resnet_reg_sweep/antunes_ae_ch16_rsd0.25_hsd0.05"
  "--dataset antunes --model resnet --features alphaearth --split 5fold --pooling multi --pool-by species --steps 300 --eval-every 15 --patch-microbatch-size 256 --no-grounded --no-sat-head --resnet-channels 16 32 64  --resnet-prior-sd 0.5  --resnet-head-prior-sd 0.1  --output-dir results/resnet_reg_sweep/antunes_ae_ch16_rsd0.5_hsd0.1"
  "--dataset antunes --model resnet --features alphaearth --split 5fold --pooling multi --pool-by species --steps 300 --eval-every 15 --patch-microbatch-size 256 --no-grounded --no-sat-head --resnet-channels 64 128 256 --resnet-prior-sd 0.15 --resnet-head-prior-sd 0.05 --output-dir results/resnet_reg_sweep/antunes_ae_ch64_rsd0.15_hsd0.05"
  "--dataset antunes --model resnet --features alphaearth --split 5fold --pooling multi --pool-by species --steps 300 --eval-every 15 --patch-microbatch-size 256 --no-grounded --no-sat-head --resnet-channels 64 128 256 --resnet-prior-sd 0.3  --resnet-head-prior-sd 0.1  --output-dir results/resnet_reg_sweep/antunes_ae_ch64_rsd0.3_hsd0.1"
)

if [[ -z "${SLURM_ARRAY_TASK_ID:-}" ]]; then
  if command -v sbatch >/dev/null 2>&1 && [[ -z "${SLURM_JOB_ID:-}" ]]; then
    echo "Sottometto i 16 esperimenti ResNet9 con RidgePenalty a SLURM..."
    sbatch "$0"
    echo "Controlla lo stato con: squeue -u $USER"
    exit 0
  else
    for idx in "${!EXPERIMENTS[@]}"; do
      echo "=== Avvio esperimento ResNet [$idx]: ${EXPERIMENTS[$idx]} ==="
      uv run --no-sync python loop_wade.py ${EXPERIMENTS[$idx]}
    done
    exit 0
  fi
fi

TASK_ID="${SLURM_ARRAY_TASK_ID}"
ARGS="${EXPERIMENTS[$TASK_ID]}"
echo "=== SLURM ResNet9 Reg Task ${TASK_ID} su $(hostname) | Args: ${ARGS} ==="
uv run --no-sync python loop_wade.py ${ARGS}
