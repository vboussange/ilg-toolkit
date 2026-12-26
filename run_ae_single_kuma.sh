#!/usr/bin/env bash
#SBATCH --job-name=ilg-ae-single
#SBATCH --partition=l40s
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=44G
#SBATCH --gres=gpu:1
#SBATCH --time=02:00:00
#SBATCH --array=0-1
#SBATCH --output=results/logs/slurm_ae_single_%A_%a.out
#SBATCH --error=results/logs/slurm_ae_single_%A_%a.err

set -euo pipefail
mkdir -p results/logs results/conductance_grids_runs
export XLA_PYTHON_CLIENT_PREALLOCATE=false
export MPLCONFIGDIR="/tmp/mpl_cache_${SLURM_JOB_ID:-0}_${SLURM_ARRAY_TASK_ID:-0}"

# Fail fast if JAX does not detect a CUDA GPU (never silently fall back to CPU)
nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv,noheader
.venv/bin/python -c "import jax; devs = jax.devices(); print('JAX devices:', devs); assert jax.default_backend() == 'gpu', f'Expected GPU, got {jax.default_backend()} ({devs})'"

if [[ "${SLURM_ARRAY_TASK_ID}" == "0" ]]; then
  OUT="results/conductance_grids_runs/wade_ll_ae_single_sd2.0"
  ARGS="--dataset wade --model loglinear --features alphaearth --split lopo --pooling single --no-grounded --no-sat-head --coeff-prior-sd 2.0 --overwrite --output-dir ${OUT}"
else
  OUT="results/conductance_grids_runs/antunes_ll_ae_single_sd0.75"
  ARGS="--dataset antunes --model loglinear --features alphaearth --split lopo --pooling single --no-grounded --no-sat-head --coeff-prior-sd 0.75 --overwrite --output-dir ${OUT}"
fi

echo "=== Start task ${SLURM_ARRAY_TASK_ID} on $(hostname) at $(date) ==="
SECONDS=0
.venv/bin/python -u loop_wade.py ${ARGS}
echo "=== Finished task ${SLURM_ARRAY_TASK_ID} in ${SECONDS}s at $(date) ==="

mkdir -p /home/adelfio/ilg-toolkit_backup/results/conductance_grids_runs /home/adelfio/ilg-toolkit_backup/results/logs
cp -a "${OUT}" /home/adelfio/ilg-toolkit_backup/results/conductance_grids_runs/
cp -a "results/logs/slurm_ae_single_${SLURM_ARRAY_JOB_ID}_${SLURM_ARRAY_TASK_ID}.out" \
      /home/adelfio/ilg-toolkit_backup/results/logs/ 2>/dev/null || true
cp -a "results/logs/slurm_ae_single_${SLURM_ARRAY_JOB_ID}_${SLURM_ARRAY_TASK_ID}.err" \
      /home/adelfio/ilg-toolkit_backup/results/logs/ 2>/dev/null || true
