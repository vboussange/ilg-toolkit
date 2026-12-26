#!/usr/bin/env bash
#SBATCH --job-name=ilg-null960
#SBATCH --partition=l40s
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=44G
#SBATCH --gres=gpu:1
#SBATCH --time=08:00:00
#SBATCH --array=0-9
#SBATCH --output=/scratch/adelfio/ilg-toolkit/results/logs/slurm_null960_%A_%a.out
#SBATCH --error=/scratch/adelfio/ilg-toolkit/results/logs/slurm_null960_%A_%a.err

set -euo pipefail

cd /scratch/adelfio/ilg-toolkit
mkdir -p results/logs results/null_shuf960
export XLA_PYTHON_CLIENT_PREALLOCATE=false
export MPLCONFIGDIR="/tmp/mpl_cache_${SLURM_JOB_ID:-0}_${SLURM_ARRAY_TASK_ID:-0}"
PYTHON="/scratch/adelfio/ilg-toolkit/.venv/bin/python"
BACKUP_ROOT="/home/adelfio/ilg-toolkit_backup"

# Fail fast if JAX does not detect a CUDA GPU (never silently fall back to CPU)
nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv,noheader
"${PYTHON}" -c "import jax; devs = jax.devices(); print('JAX devices:', devs); assert jax.default_backend() == 'gpu', f'Expected GPU backend, got {jax.default_backend()} ({devs})'"

# 10 esperimenti null-control (reshuffling casuale celle 960 m, stessa permutazione per GEOS/AE/RGA):
#   0..1 : Wade    LL GEOS Single (sd=3.0) & Pooled (sd=7.0)
#   2..3 : Antunes LL GEOS Single (sd=1.5) & Pooled evo_unit (sd=1.0)
#   4..5 : Wade    LL AE   Single (sd=2.0) & Pooled (sd=3.0)
#   6..7 : Antunes LL AE   Single (sd=0.75) & Pooled evo_unit (sd=0.5)
#   8..9 : Wade    C=0 Holder GEOS Pooled (lsd=7.0) & AE Pooled (lsd=3.0)
EXPERIMENTS=(
  "--dataset wade --model loglinear --features geos --processed-dir data/wade2025/processed_geos_shuf960 --split lopo --pooling single --steps 400 --no-grounded --no-sat-head --coeff-prior-sd 3.0 --overwrite --output-dir results/null_shuf960/wade_ll_geos_single_sd3.0_shuf960"
  "--dataset wade --model loglinear --features geos --processed-dir data/wade2025/processed_geos_shuf960 --split lopo --pooling multi --pool-by evo_unit --steps 800 --no-grounded --no-sat-head --coeff-prior-sd 7.0 --overwrite --output-dir results/null_shuf960/wade_ll_geos_pooled_sd7.0_shuf960"
  "--dataset antunes --model loglinear --features geos --processed-dir data/antunes/processed_geos_shuf960 --split lopo --pooling single --steps 400 --no-grounded --no-sat-head --coeff-prior-sd 1.5 --overwrite --output-dir results/null_shuf960/antunes_ll_geos_single_sd1.5_shuf960"
  "--dataset antunes --model loglinear --features geos --processed-dir data/antunes/processed_geos_shuf960 --split lopo --pooling multi --pool-by evo_unit --steps 400 --no-grounded --no-sat-head --coeff-prior-sd 1.0 --overwrite --output-dir results/null_shuf960/antunes_ll_geos_pooled_sd1.0_shuf960"
  "--dataset wade --model loglinear --features alphaearth --processed-dir data/wade2025/processed_alphaearth_shuf960 --split lopo --pooling single --steps 400 --no-grounded --no-sat-head --coeff-prior-sd 2.0 --overwrite --output-dir results/null_shuf960/wade_ll_ae_single_sd2.0_shuf960"
  "--dataset wade --model loglinear --features alphaearth --processed-dir data/wade2025/processed_alphaearth_shuf960 --split lopo --pooling multi --pool-by evo_unit --steps 800 --no-grounded --no-sat-head --coeff-prior-sd 3.0 --overwrite --output-dir results/null_shuf960/wade_ll_ae_pooled_sd3.0_shuf960"
  "--dataset antunes --model loglinear --features alphaearth --processed-dir data/antunes/processed_alphaearth_shuf960 --split lopo --pooling single --steps 400 --no-grounded --no-sat-head --coeff-prior-sd 0.75 --overwrite --output-dir results/null_shuf960/antunes_ll_ae_single_sd0.75_shuf960"
  "--dataset antunes --model loglinear --features alphaearth --processed-dir data/antunes/processed_alphaearth_shuf960 --split lopo --pooling multi --pool-by evo_unit --steps 400 --no-grounded --no-sat-head --coeff-prior-sd 0.5 --overwrite --output-dir results/null_shuf960/antunes_ll_ae_pooled_sd0.5_shuf960"
  "--dataset wade --model micro_cnn --features geos --processed-dir data/wade2025/processed_geos_shuf960 --split lopo --pooling multi --pool-by evo_unit --steps 800 --no-grounded --no-sat-head --coeff-prior-sd 7.0 --microcnn-channels 0 --microcnn-prior-sd 0.10 --microcnn-dir-prior-sd 0.08 --microcnn-alpha-prior-sd 0.20 --microcnn-alpha-max 1.5 --overwrite --output-dir results/null_shuf960/wade_geos_pooled_c0_holder_lsd7.0_asd0.2_shuf960"
  "--dataset wade --model micro_cnn --features alphaearth --processed-dir data/wade2025/processed_alphaearth_shuf960 --split lopo --pooling multi --pool-by evo_unit --steps 800 --no-grounded --no-sat-head --coeff-prior-sd 3.0 --microcnn-channels 0 --microcnn-prior-sd 0.10 --microcnn-dir-prior-sd 0.08 --microcnn-alpha-prior-sd 0.20 --microcnn-alpha-max 1.5 --overwrite --output-dir results/null_shuf960/wade_ae_pooled_c0_holder_lsd3.0_asd0.2_shuf960"
)

TASK_ID="${SLURM_ARRAY_TASK_ID}"
ARGS="${EXPERIMENTS[$TASK_ID]}"
OUT_DIR="$(echo "${ARGS}" | awk '{for (i=1; i<=NF; i++) if ($i=="--output-dir") print $(i+1)}')"

echo "=== Start Kuma Null-960m Task ${TASK_ID} on $(hostname) at $(date) ==="
echo "Args: ${ARGS}"
SECONDS=0
"${PYTHON}" -u loop_wade.py ${ARGS}
echo "=== Finished Kuma Null-960m Task ${TASK_ID} in ${SECONDS}s at $(date) ==="

mkdir -p "${BACKUP_ROOT}/results/null_shuf960" "${BACKUP_ROOT}/results/logs"
cp -a "${OUT_DIR}" "${BACKUP_ROOT}/results/null_shuf960/"
cp -a "results/logs/slurm_null960_${SLURM_ARRAY_JOB_ID}_${TASK_ID}.out" "${BACKUP_ROOT}/results/logs/" 2>/dev/null || true
cp -a "results/logs/slurm_null960_${SLURM_ARRAY_JOB_ID}_${TASK_ID}.err" "${BACKUP_ROOT}/results/logs/" 2>/dev/null || true
echo "=== Backed up ${OUT_DIR} to ${BACKUP_ROOT}/results/null_shuf960/ ==="
