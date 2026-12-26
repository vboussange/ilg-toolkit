#!/usr/bin/env bash
#SBATCH --job-name=ilg-hsingle
#SBATCH --partition=l40s
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=44G
#SBATCH --gres=gpu:1
#SBATCH --time=06:00:00
#SBATCH --array=0-3
#SBATCH --output=/scratch/adelfio/ilg-toolkit/results/logs/slurm_hsingle_%A_%a.out
#SBATCH --error=/scratch/adelfio/ilg-toolkit/results/logs/slurm_hsingle_%A_%a.err

set -euo pipefail

cd /scratch/adelfio/ilg-toolkit
mkdir -p results/logs results/holder_single_sweep
export XLA_PYTHON_CLIENT_PREALLOCATE=false
export MPLCONFIGDIR="/tmp/mpl_cache_${SLURM_JOB_ID:-0}_${SLURM_ARRAY_TASK_ID:-0}"
PYTHON="/scratch/adelfio/ilg-toolkit/.venv/bin/python"
BACKUP_ROOT="/home/adelfio/ilg-toolkit_backup"

# Fail fast if JAX does not detect a CUDA GPU (never silently fall back to CPU)
nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv,noheader
"${PYTHON}" -c "import jax; devs = jax.devices(); print('JAX devices:', devs); assert jax.default_backend() == 'gpu', f'Expected GPU backend, got {jax.default_backend()} ({devs})'"

# 4 task x 5 sigma = 20 full LOPO C=0 Holder Single-Region runs:
#   0 : Wade    GEOS       sigma in {1.0, 2.0, 3.0, 5.0, 7.0}
#   1 : Wade    AlphaEarth sigma in {0.75, 1.5, 2.0, 3.0, 5.0}
#   2 : Antunes GEOS       sigma in {0.5, 1.0, 1.5, 3.0, 5.0}
#   3 : Antunes AlphaEarth sigma in {0.25, 0.5, 0.75, 1.0, 1.5}
TASK_ID="${SLURM_ARRAY_TASK_ID}"
case "${TASK_ID}" in
  0)
    DATASET="wade"
    FEATURES="geos"
    FEAT_TAG="geos"
    SIGMAS=(1.0 2.0 3.0 5.0 7.0)
    ;;
  1)
    DATASET="wade"
    FEATURES="alphaearth"
    FEAT_TAG="ae"
    SIGMAS=(0.75 1.5 2.0 3.0 5.0)
    ;;
  2)
    DATASET="antunes"
    FEATURES="geos"
    FEAT_TAG="geos"
    SIGMAS=(0.5 1.0 1.5 3.0 5.0)
    ;;
  3)
    DATASET="antunes"
    FEATURES="alphaearth"
    FEAT_TAG="ae"
    SIGMAS=(0.25 0.5 0.75 1.0 1.5)
    ;;
  *)
    echo "Unexpected SLURM_ARRAY_TASK_ID=${TASK_ID}" >&2
    exit 1
    ;;
esac

mkdir -p "${BACKUP_ROOT}/results/holder_single_sweep" "${BACKUP_ROOT}/results/logs"

echo "=== Start Kuma C=0 Holder Single Sweep Task ${TASK_ID} (${DATASET} ${FEATURES}) on $(hostname) at $(date) ==="
for SD in "${SIGMAS[@]}"; do
  OUT_DIR="results/holder_single_sweep/${DATASET}_${FEAT_TAG}_single_c0_holder_lsd${SD}_asd0.2"
  ARGS="--dataset ${DATASET} --model micro_cnn --features ${FEATURES} --split lopo --pooling single --steps 400 --no-grounded --no-sat-head --coeff-prior-sd ${SD} --microcnn-channels 0 --microcnn-prior-sd 0.10 --microcnn-dir-prior-sd 0.08 --microcnn-alpha-prior-sd 0.20 --microcnn-alpha-max 1.5 --overwrite --output-dir ${OUT_DIR}"
  echo "--- [${DATASET}/${FEAT_TAG} sd=${SD}] Start at $(date) ---"
  SECONDS=0
  "${PYTHON}" -u loop_wade.py ${ARGS}
  echo "--- [${DATASET}/${FEAT_TAG} sd=${SD}] Finished in ${SECONDS}s at $(date) ---"
  cp -a "${OUT_DIR}" "${BACKUP_ROOT}/results/holder_single_sweep/"
done

cp -a "results/logs/slurm_hsingle_${SLURM_ARRAY_JOB_ID}_${TASK_ID}.out" "${BACKUP_ROOT}/results/logs/" 2>/dev/null || true
cp -a "results/logs/slurm_hsingle_${SLURM_ARRAY_JOB_ID}_${TASK_ID}.err" "${BACKUP_ROOT}/results/logs/" 2>/dev/null || true
echo "=== Finished & backed up Task ${TASK_ID} at $(date) ==="
