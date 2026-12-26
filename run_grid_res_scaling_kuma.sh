#!/usr/bin/env bash
#SBATCH --job-name=ilg-gridres
#SBATCH --partition=l40s
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=44G
#SBATCH --gres=gpu:1
#SBATCH --time=36:00:00
#SBATCH --array=0-11
#SBATCH --output=/scratch/adelfio/ilg-toolkit/results/logs/slurm_gridres_%A_%a.out
#SBATCH --error=/scratch/adelfio/ilg-toolkit/results/logs/slurm_gridres_%A_%a.err

set -euo pipefail

cd /scratch/adelfio/ilg-toolkit
mkdir -p results/logs results/grid_res_scaling
export XLA_PYTHON_CLIENT_PREALLOCATE=false
export MPLCONFIGDIR="/tmp/mpl_cache_${SLURM_JOB_ID:-0}_${SLURM_ARRAY_TASK_ID:-0}"
PYTHON="/scratch/adelfio/ilg-toolkit/.venv/bin/python"
BACKUP_ROOT="/home/adelfio/ilg-toolkit_backup"

# Fail fast if JAX does not detect a CUDA GPU (never silently fall back to CPU)
nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv,noheader
"${PYTHON}" -c "import jax; devs = jax.devices(); print('JAX devices:', devs); assert jax.default_backend() == 'gpu', f'Expected GPU backend, got {jax.default_backend()} ({devs})'"

# Scaling risoluzione griglia di training: patch-size 16/8/4/2 = celle da 480/240/120/60 m
EXPERIMENTS=(
  "--dataset wade --model loglinear --features alphaearth --split lopo --no-grounded --no-sat-head --overwrite --pooling single --steps 400 --patch-size 16 --coeff-prior-sd 2.0 --output-dir results/grid_res_scaling/wade_ll_ae_single_sd2.0_ps16_480m"
  "--dataset wade --model loglinear --features alphaearth --split lopo --no-grounded --no-sat-head --overwrite --pooling single --steps 400 --patch-size 8 --coeff-prior-sd 2.0 --output-dir results/grid_res_scaling/wade_ll_ae_single_sd2.0_ps8_240m"
  "--dataset wade --model loglinear --features alphaearth --split lopo --no-grounded --no-sat-head --overwrite --pooling single --steps 400 --patch-size 4 --coeff-prior-sd 2.0 --output-dir results/grid_res_scaling/wade_ll_ae_single_sd2.0_ps4_120m"
  "--dataset wade --model loglinear --features alphaearth --split lopo --no-grounded --no-sat-head --overwrite --pooling single --steps 400 --patch-size 2 --coeff-prior-sd 2.0 --output-dir results/grid_res_scaling/wade_ll_ae_single_sd2.0_ps2_60m"
  "--dataset wade --model loglinear --features alphaearth --split lopo --no-grounded --no-sat-head --overwrite --pooling multi --pool-by evo_unit --steps 800 --patch-size 16 --coeff-prior-sd 3.0 --output-dir results/grid_res_scaling/wade_ll_ae_pooled_sd3.0_ps16_480m"
  "--dataset wade --model loglinear --features geo --split lopo --no-grounded --no-sat-head --overwrite --pooling multi --pool-by evo_unit --steps 800 --patch-size 16 --coeff-prior-sd 7.0 --output-dir results/grid_res_scaling/wade_ll_geo_pooled_sd7.0_ps16_480m"
  "--dataset wade --model micro_cnn --features alphaearth --split lopo --no-grounded --no-sat-head --overwrite --pooling multi --pool-by evo_unit --steps 800 --patch-size 16 --coeff-prior-sd 3.0 --microcnn-channels 0 --microcnn-prior-sd 0.10 --microcnn-dir-prior-sd 0.08 --microcnn-alpha-prior-sd 0.20 --microcnn-alpha-max 1.5 --output-dir results/grid_res_scaling/wade_ae_pooled_c0_holder_ps16_480m"
  "--dataset antunes --model loglinear --features geo --split lopo --no-grounded --no-sat-head --overwrite --pooling multi --pool-by evo_unit --steps 400 --patch-size 16 --coeff-prior-sd 1.0 --output-dir results/grid_res_scaling/antunes_ll_geo_pooled_sd1.0_ps16_480m"
  "--dataset antunes --model loglinear --features alphaearth --split lopo --no-grounded --no-sat-head --overwrite --pooling multi --pool-by evo_unit --steps 400 --patch-size 16 --coeff-prior-sd 0.5 --output-dir results/grid_res_scaling/antunes_ll_ae_pooled_sd0.5_ps16_480m"
  "--dataset wade --model loglinear --features alphaearth --split lopo --no-grounded --no-sat-head --overwrite --pooling multi --pool-by evo_unit --steps 800 --patch-size 8 --coeff-prior-sd 3.0 --output-dir results/grid_res_scaling/wade_ll_ae_pooled_sd3.0_ps8_240m"
  "--dataset antunes --model loglinear --features geo --split lopo --no-grounded --no-sat-head --overwrite --pooling multi --pool-by evo_unit --steps 400 --patch-size 8 --coeff-prior-sd 1.0 --output-dir results/grid_res_scaling/antunes_ll_geo_pooled_sd1.0_ps8_240m"
  "--dataset wade --model micro_cnn --features alphaearth --split lopo --no-grounded --no-sat-head --overwrite --pooling multi --pool-by evo_unit --steps 800 --patch-size 8 --coeff-prior-sd 3.0 --microcnn-channels 0 --microcnn-prior-sd 0.10 --microcnn-dir-prior-sd 0.08 --microcnn-alpha-prior-sd 0.20 --microcnn-alpha-max 1.5 --output-dir results/grid_res_scaling/wade_ae_pooled_c0_holder_ps8_240m"
)

TASK_ID="${SLURM_ARRAY_TASK_ID}"
ARGS="${EXPERIMENTS[$TASK_ID]}"
OUT_DIR="$(echo "${ARGS}" | awk '{for (i=1; i<=NF; i++) if ($i=="--output-dir") print $(i+1)}')"

echo "=== Start Kuma GridRes Task ${TASK_ID} on $(hostname) at $(date) ==="
echo "Args: ${ARGS}"
SECONDS=0
"${PYTHON}" -u loop_wade.py ${ARGS}
echo "=== Finished Kuma GridRes Task ${TASK_ID} in ${SECONDS}s at $(date) ==="

mkdir -p "${BACKUP_ROOT}/results/grid_res_scaling" "${BACKUP_ROOT}/results/logs"
cp -a "${OUT_DIR}" "${BACKUP_ROOT}/results/grid_res_scaling/"
cp -a "results/logs/slurm_gridres_${SLURM_ARRAY_JOB_ID}_${TASK_ID}.out" "${BACKUP_ROOT}/results/logs/" 2>/dev/null || true
cp -a "results/logs/slurm_gridres_${SLURM_ARRAY_JOB_ID}_${TASK_ID}.err" "${BACKUP_ROOT}/results/logs/" 2>/dev/null || true
echo "=== Backed up ${OUT_DIR} to ${BACKUP_ROOT}/results/grid_res_scaling/ ==="
