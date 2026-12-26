#!/usr/bin/env bash
#SBATCH --job-name=ilg-rn-sreg
#SBATCH --partition=gpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=48G
#SBATCH --gres=gpu:1
#SBATCH --time=02:00:00
#SBATCH --array=0-11
#SBATCH --output=/scratch/izar/adelfio/ilg-toolkit/results/logs/slurm_rn_sreg_%A_%a.out
#SBATCH --error=/scratch/izar/adelfio/ilg-toolkit/results/logs/slurm_rn_sreg_%A_%a.err

set -euo pipefail

cd /scratch/izar/adelfio/ilg-toolkit
mkdir -p results/logs results/resnet_multispecies_sweep results/resnet_reg_sweep
export UV_LINK_MODE=copy
export XLA_PYTHON_CLIENT_PREALLOCATE=false

# Estensione sweep regolarizzazione forte su ResNet9 ch16 (5-fold):
#   0..2:   antunes geo        ms3 (evo_unit)
#   3..5:   antunes alphaearth ms3 (evo_unit)
#   6..8:   wade    geo        single-species
#   9..11:  wade    alphaearth single-species
EXPERIMENTS=(
  "--dataset antunes --model resnet --features geo        --split 5fold --pooling multi --pool-by evo_unit --multispecies --steps 300 --eval-every 15 --patch-microbatch-size 256 --no-grounded --no-sat-head --resnet-channels 16 32 64 --resnet-prior-sd 0.08 --resnet-head-prior-sd 0.015 --output-dir results/resnet_multispecies_sweep/antunes_geo_ms3_ch16_rsd0.08_hsd0.015"
  "--dataset antunes --model resnet --features geo        --split 5fold --pooling multi --pool-by evo_unit --multispecies --steps 300 --eval-every 15 --patch-microbatch-size 256 --no-grounded --no-sat-head --resnet-channels 16 32 64 --resnet-prior-sd 0.04 --resnet-head-prior-sd 0.008 --output-dir results/resnet_multispecies_sweep/antunes_geo_ms3_ch16_rsd0.04_hsd0.008"
  "--dataset antunes --model resnet --features geo        --split 5fold --pooling multi --pool-by evo_unit --multispecies --steps 300 --eval-every 15 --patch-microbatch-size 256 --no-grounded --no-sat-head --resnet-channels 16 32 64 --resnet-prior-sd 0.02 --resnet-head-prior-sd 0.004 --output-dir results/resnet_multispecies_sweep/antunes_geo_ms3_ch16_rsd0.02_hsd0.004"
  "--dataset antunes --model resnet --features alphaearth --split 5fold --pooling multi --pool-by evo_unit --multispecies --steps 300 --eval-every 15 --patch-microbatch-size 256 --no-grounded --no-sat-head --resnet-channels 16 32 64 --resnet-prior-sd 0.08 --resnet-head-prior-sd 0.015 --output-dir results/resnet_multispecies_sweep/antunes_ae_ms3_ch16_rsd0.08_hsd0.015"
  "--dataset antunes --model resnet --features alphaearth --split 5fold --pooling multi --pool-by evo_unit --multispecies --steps 300 --eval-every 15 --patch-microbatch-size 256 --no-grounded --no-sat-head --resnet-channels 16 32 64 --resnet-prior-sd 0.04 --resnet-head-prior-sd 0.008 --output-dir results/resnet_multispecies_sweep/antunes_ae_ms3_ch16_rsd0.04_hsd0.008"
  "--dataset antunes --model resnet --features alphaearth --split 5fold --pooling multi --pool-by evo_unit --multispecies --steps 300 --eval-every 15 --patch-microbatch-size 256 --no-grounded --no-sat-head --resnet-channels 16 32 64 --resnet-prior-sd 0.02 --resnet-head-prior-sd 0.004 --output-dir results/resnet_multispecies_sweep/antunes_ae_ms3_ch16_rsd0.02_hsd0.004"
  "--dataset wade    --model resnet --features geo        --split 5fold --pooling multi --pool-by species               --steps 300 --eval-every 15 --patch-microbatch-size 256 --no-grounded --no-sat-head --resnet-channels 16 32 64 --resnet-prior-sd 0.08 --resnet-head-prior-sd 0.015 --output-dir results/resnet_reg_sweep/wade_geo_ch16_rsd0.08_hsd0.015"
  "--dataset wade    --model resnet --features geo        --split 5fold --pooling multi --pool-by species               --steps 300 --eval-every 15 --patch-microbatch-size 256 --no-grounded --no-sat-head --resnet-channels 16 32 64 --resnet-prior-sd 0.04 --resnet-head-prior-sd 0.008 --output-dir results/resnet_reg_sweep/wade_geo_ch16_rsd0.04_hsd0.008"
  "--dataset wade    --model resnet --features geo        --split 5fold --pooling multi --pool-by species               --steps 300 --eval-every 15 --patch-microbatch-size 256 --no-grounded --no-sat-head --resnet-channels 16 32 64 --resnet-prior-sd 0.02 --resnet-head-prior-sd 0.004 --output-dir results/resnet_reg_sweep/wade_geo_ch16_rsd0.02_hsd0.004"
  "--dataset wade    --model resnet --features alphaearth --split 5fold --pooling multi --pool-by species               --steps 300 --eval-every 15 --patch-microbatch-size 256 --no-grounded --no-sat-head --resnet-channels 16 32 64 --resnet-prior-sd 0.08 --resnet-head-prior-sd 0.015 --output-dir results/resnet_reg_sweep/wade_ae_ch16_rsd0.08_hsd0.015"
  "--dataset wade    --model resnet --features alphaearth --split 5fold --pooling multi --pool-by species               --steps 300 --eval-every 15 --patch-microbatch-size 256 --no-grounded --no-sat-head --resnet-channels 16 32 64 --resnet-prior-sd 0.04 --resnet-head-prior-sd 0.008 --output-dir results/resnet_reg_sweep/wade_ae_ch16_rsd0.04_hsd0.008"
  "--dataset wade    --model resnet --features alphaearth --split 5fold --pooling multi --pool-by species               --steps 300 --eval-every 15 --patch-microbatch-size 256 --no-grounded --no-sat-head --resnet-channels 16 32 64 --resnet-prior-sd 0.02 --resnet-head-prior-sd 0.004 --output-dir results/resnet_reg_sweep/wade_ae_ch16_rsd0.02_hsd0.004"
)

if [[ -z "${SLURM_ARRAY_TASK_ID:-}" ]]; then
  if command -v sbatch >/dev/null 2>&1 && [[ -z "${SLURM_JOB_ID:-}" ]]; then
    echo "Sottometto i 12 esperimenti ResNet9 a regolarizzazione forte a SLURM..."
    sbatch "$0"
    echo "Controlla lo stato con: squeue -u $USER"
    exit 0
  else
    for idx in "${!EXPERIMENTS[@]}"; do
      echo "=== Avvio esperimento ResNet Strong Reg [$idx]: ${EXPERIMENTS[$idx]} ==="
      .venv/bin/python loop_wade.py ${EXPERIMENTS[$idx]}
    done
    exit 0
  fi
fi

TASK_ID="${SLURM_ARRAY_TASK_ID}"
ARGS="${EXPERIMENTS[$TASK_ID]}"
echo "=== SLURM ResNet9 Strong Reg Task ${TASK_ID} su $(hostname) | Args: ${ARGS} ==="
.venv/bin/python loop_wade.py ${ARGS}
