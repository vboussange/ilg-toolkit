#!/usr/bin/env bash
#SBATCH --job-name=ilg-hmlp
#SBATCH --partition=l40s
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=44G
#SBATCH --gres=gpu:1
#SBATCH --time=12:00:00
#SBATCH --array=0-7
#SBATCH --output=/scratch/adelfio/ilg-toolkit/results/logs/slurm_hmlp_%A_%a.out
#SBATCH --error=/scratch/adelfio/ilg-toolkit/results/logs/slurm_hmlp_%A_%a.err

set -euo pipefail

cd /scratch/adelfio/ilg-toolkit
mkdir -p results/logs results/holder_mlp_pooled
export XLA_PYTHON_CLIENT_PREALLOCATE=false
export MPLCONFIGDIR="/tmp/mpl_cache_${SLURM_JOB_ID:-0}_${SLURM_ARRAY_TASK_ID:-0}"
PYTHON="/scratch/adelfio/ilg-toolkit/.venv/bin/python"
BACKUP_ROOT="/home/adelfio/ilg-toolkit_backup"

# Fail fast if JAX does not detect a CUDA GPU (never silently fall back to CPU)
nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv,noheader
"${PYTHON}" -c "import jax; devs = jax.devices(); print('JAX devices:', devs); assert jax.default_backend() == 'gpu', f'Expected GPU backend, got {jax.default_backend()} ({devs})'"

# 8 esperimenti Pixel-wise Residual MLP (H=32, 64) + Generalized Holder Pooling (30 m -> 960 m) Pooled:
#   0..1 : Wade    GEOS       H=32 (csd=0.12) & H=64 (csd=0.18), lsd=7.0
#   2..3 : Wade    AlphaEarth H=32 (csd=0.10) & H=64 (csd=0.15), lsd=3.0
#   4..5 : Antunes GEOS       H=32 (csd=0.12) & H=64 (csd=0.18), lsd=1.0
#   6..7 : Antunes AlphaEarth H=32 (csd=0.10) & H=64 (csd=0.15), lsd=0.5
EXPERIMENTS=(
  "--dataset wade --model micro_cnn --microcnn-no-spatial --features geos --split lopo --pooling multi --pool-by evo_unit --steps 800 --no-grounded --no-sat-head --coeff-prior-sd 7.0 --microcnn-channels 32 --microcnn-prior-sd 0.12 --microcnn-dir-prior-sd 0.25 --microcnn-alpha-prior-sd 0.20 --microcnn-alpha-max 1.5 --overwrite --output-dir results/holder_mlp_pooled/wade_geos_pooled_hmlp32_lsd7.0_csd0.12_dsd0.25_asd0.2"
  "--dataset wade --model micro_cnn --microcnn-no-spatial --features geos --split lopo --pooling multi --pool-by evo_unit --steps 800 --no-grounded --no-sat-head --coeff-prior-sd 7.0 --microcnn-channels 64 --microcnn-prior-sd 0.18 --microcnn-dir-prior-sd 0.25 --microcnn-alpha-prior-sd 0.20 --microcnn-alpha-max 1.5 --overwrite --output-dir results/holder_mlp_pooled/wade_geos_pooled_hmlp64_lsd7.0_csd0.18_dsd0.25_asd0.2"
  "--dataset wade --model micro_cnn --microcnn-no-spatial --features alphaearth --split lopo --pooling multi --pool-by evo_unit --steps 800 --no-grounded --no-sat-head --coeff-prior-sd 3.0 --microcnn-channels 32 --microcnn-prior-sd 0.10 --microcnn-dir-prior-sd 0.25 --microcnn-alpha-prior-sd 0.20 --microcnn-alpha-max 1.5 --overwrite --output-dir results/holder_mlp_pooled/wade_ae_pooled_hmlp32_lsd3.0_csd0.10_dsd0.25_asd0.2"
  "--dataset wade --model micro_cnn --microcnn-no-spatial --features alphaearth --split lopo --pooling multi --pool-by evo_unit --steps 800 --no-grounded --no-sat-head --coeff-prior-sd 3.0 --microcnn-channels 64 --microcnn-prior-sd 0.15 --microcnn-dir-prior-sd 0.25 --microcnn-alpha-prior-sd 0.20 --microcnn-alpha-max 1.5 --overwrite --output-dir results/holder_mlp_pooled/wade_ae_pooled_hmlp64_lsd3.0_csd0.15_dsd0.25_asd0.2"
  "--dataset antunes --model micro_cnn --microcnn-no-spatial --features geos --split lopo --pooling multi --pool-by evo_unit --steps 400 --no-grounded --no-sat-head --coeff-prior-sd 1.0 --microcnn-channels 32 --microcnn-prior-sd 0.12 --microcnn-dir-prior-sd 0.25 --microcnn-alpha-prior-sd 0.20 --microcnn-alpha-max 1.5 --overwrite --output-dir results/holder_mlp_pooled/antunes_geos_pooled_hmlp32_lsd1.0_csd0.12_dsd0.25_asd0.2"
  "--dataset antunes --model micro_cnn --microcnn-no-spatial --features geos --split lopo --pooling multi --pool-by evo_unit --steps 400 --no-grounded --no-sat-head --coeff-prior-sd 1.0 --microcnn-channels 64 --microcnn-prior-sd 0.18 --microcnn-dir-prior-sd 0.25 --microcnn-alpha-prior-sd 0.20 --microcnn-alpha-max 1.5 --overwrite --output-dir results/holder_mlp_pooled/antunes_geos_pooled_hmlp64_lsd1.0_csd0.18_dsd0.25_asd0.2"
  "--dataset antunes --model micro_cnn --microcnn-no-spatial --features alphaearth --split lopo --pooling multi --pool-by evo_unit --steps 400 --no-grounded --no-sat-head --coeff-prior-sd 0.5 --microcnn-channels 32 --microcnn-prior-sd 0.10 --microcnn-dir-prior-sd 0.25 --microcnn-alpha-prior-sd 0.20 --microcnn-alpha-max 1.5 --overwrite --output-dir results/holder_mlp_pooled/antunes_ae_pooled_hmlp32_lsd0.5_csd0.10_dsd0.25_asd0.2"
  "--dataset antunes --model micro_cnn --microcnn-no-spatial --features alphaearth --split lopo --pooling multi --pool-by evo_unit --steps 400 --no-grounded --no-sat-head --coeff-prior-sd 0.5 --microcnn-channels 64 --microcnn-prior-sd 0.15 --microcnn-dir-prior-sd 0.25 --microcnn-alpha-prior-sd 0.20 --microcnn-alpha-max 1.5 --overwrite --output-dir results/holder_mlp_pooled/antunes_ae_pooled_hmlp64_lsd0.5_csd0.15_dsd0.25_asd0.2"
)

TASK_ID="${SLURM_ARRAY_TASK_ID}"
ARGS="${EXPERIMENTS[$TASK_ID]}"
OUT_DIR="$(echo "${ARGS}" | awk '{for (i=1; i<=NF; i++) if ($i=="--output-dir") print $(i+1)}')"

echo "=== Start Kuma Holder-MLP Task ${TASK_ID} on $(hostname) at $(date) ==="
echo "Args: ${ARGS}"
SECONDS=0
"${PYTHON}" -u loop_wade.py ${ARGS}
echo "=== Finished Kuma Holder-MLP Task ${TASK_ID} in ${SECONDS}s at $(date) ==="

mkdir -p "${BACKUP_ROOT}/results/holder_mlp_pooled" "${BACKUP_ROOT}/results/logs"
cp -a "${OUT_DIR}" "${BACKUP_ROOT}/results/holder_mlp_pooled/"
cp -a "results/logs/slurm_hmlp_${SLURM_ARRAY_JOB_ID}_${TASK_ID}.out" "${BACKUP_ROOT}/results/logs/" 2>/dev/null || true
cp -a "results/logs/slurm_hmlp_${SLURM_ARRAY_JOB_ID}_${TASK_ID}.err" "${BACKUP_ROOT}/results/logs/" 2>/dev/null || true
echo "=== Backed up ${OUT_DIR} to ${BACKUP_ROOT}/results/holder_mlp_pooled/ ==="
