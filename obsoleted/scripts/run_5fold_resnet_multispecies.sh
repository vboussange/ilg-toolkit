#!/usr/bin/env bash
#SBATCH --job-name=ilg-rn-ms
#SBATCH --partition=gpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=48G
#SBATCH --gres=gpu:1
#SBATCH --time=03:00:00
#SBATCH --array=0-7
#SBATCH --output=/scratch/izar/adelfio/ilg-toolkit/results/logs/slurm_rn_ms_%A_%a.out
#SBATCH --error=/scratch/izar/adelfio/ilg-toolkit/results/logs/slurm_rn_ms_%A_%a.err

set -euo pipefail

cd /scratch/izar/adelfio/ilg-toolkit
mkdir -p results/logs results/resnet_multispecies_sweep
export UV_LINK_MODE=copy
export XLA_PYTHON_CLIENT_PREALLOCATE=false

# Antunes 5-Fold Multi-Species ResNet9 (unica dorsale CNN condivisa su tutte le 9 regioni + teste per specie/evo_unit):
#   0..1: geo        | --pool-by species  (2 conduttanze: Lm, Lv)
#   2..3: geo        | --pool-by evo_unit (3 conduttanze: Lm, Lvv, Lva)
#   4..5: alphaearth | --pool-by species  (2 conduttanze: Lm, Lv)
#   6..7: alphaearth | --pool-by evo_unit (3 conduttanze: Lm, Lvv, Lva)
EXPERIMENTS=(
  "--dataset antunes --model resnet --features geo        --split 5fold --pooling multi --pool-by species  --multispecies --steps 300 --eval-every 15 --patch-microbatch-size 256 --no-grounded --no-sat-head --resnet-channels 16 32 64 --resnet-prior-sd 0.25 --resnet-head-prior-sd 0.05 --output-dir results/resnet_multispecies_sweep/antunes_geo_ms2_ch16_rsd0.25_hsd0.05"
  "--dataset antunes --model resnet --features geo        --split 5fold --pooling multi --pool-by species  --multispecies --steps 300 --eval-every 15 --patch-microbatch-size 256 --no-grounded --no-sat-head --resnet-channels 16 32 64 --resnet-prior-sd 0.15 --resnet-head-prior-sd 0.03 --output-dir results/resnet_multispecies_sweep/antunes_geo_ms2_ch16_rsd0.15_hsd0.03"
  "--dataset antunes --model resnet --features geo        --split 5fold --pooling multi --pool-by evo_unit --multispecies --steps 300 --eval-every 15 --patch-microbatch-size 256 --no-grounded --no-sat-head --resnet-channels 16 32 64 --resnet-prior-sd 0.25 --resnet-head-prior-sd 0.05 --output-dir results/resnet_multispecies_sweep/antunes_geo_ms3_ch16_rsd0.25_hsd0.05"
  "--dataset antunes --model resnet --features geo        --split 5fold --pooling multi --pool-by evo_unit --multispecies --steps 300 --eval-every 15 --patch-microbatch-size 256 --no-grounded --no-sat-head --resnet-channels 16 32 64 --resnet-prior-sd 0.15 --resnet-head-prior-sd 0.03 --output-dir results/resnet_multispecies_sweep/antunes_geo_ms3_ch16_rsd0.15_hsd0.03"
  "--dataset antunes --model resnet --features alphaearth --split 5fold --pooling multi --pool-by species  --multispecies --steps 300 --eval-every 15 --patch-microbatch-size 256 --no-grounded --no-sat-head --resnet-channels 16 32 64 --resnet-prior-sd 0.25 --resnet-head-prior-sd 0.05 --output-dir results/resnet_multispecies_sweep/antunes_ae_ms2_ch16_rsd0.25_hsd0.05"
  "--dataset antunes --model resnet --features alphaearth --split 5fold --pooling multi --pool-by species  --multispecies --steps 300 --eval-every 15 --patch-microbatch-size 256 --no-grounded --no-sat-head --resnet-channels 16 32 64 --resnet-prior-sd 0.15 --resnet-head-prior-sd 0.03 --output-dir results/resnet_multispecies_sweep/antunes_ae_ms2_ch16_rsd0.15_hsd0.03"
  "--dataset antunes --model resnet --features alphaearth --split 5fold --pooling multi --pool-by evo_unit --multispecies --steps 300 --eval-every 15 --patch-microbatch-size 256 --no-grounded --no-sat-head --resnet-channels 16 32 64 --resnet-prior-sd 0.25 --resnet-head-prior-sd 0.05 --output-dir results/resnet_multispecies_sweep/antunes_ae_ms3_ch16_rsd0.25_hsd0.05"
  "--dataset antunes --model resnet --features alphaearth --split 5fold --pooling multi --pool-by evo_unit --multispecies --steps 300 --eval-every 15 --patch-microbatch-size 256 --no-grounded --no-sat-head --resnet-channels 16 32 64 --resnet-prior-sd 0.15 --resnet-head-prior-sd 0.03 --output-dir results/resnet_multispecies_sweep/antunes_ae_ms3_ch16_rsd0.15_hsd0.03"
)

if [[ -z "${SLURM_ARRAY_TASK_ID:-}" ]]; then
  if command -v sbatch >/dev/null 2>&1 && [[ -z "${SLURM_JOB_ID:-}" ]]; then
    echo "Sottometto gli 8 esperimenti ResNet9 Multi-Species a SLURM..."
    sbatch "$0"
    echo "Controlla lo stato con: squeue -u $USER"
    exit 0
  else
    for idx in "${!EXPERIMENTS[@]}"; do
      echo "=== Avvio esperimento ResNet MS [$idx]: ${EXPERIMENTS[$idx]} ==="
      uv run --no-sync python loop_wade.py ${EXPERIMENTS[$idx]}
    done
    exit 0
  fi
fi

TASK_ID="${SLURM_ARRAY_TASK_ID}"
ARGS="${EXPERIMENTS[$TASK_ID]}"
echo "=== SLURM ResNet9 Multi-Species Task ${TASK_ID} su $(hostname) | Args: ${ARGS} ==="
uv run --no-sync python loop_wade.py ${ARGS}
