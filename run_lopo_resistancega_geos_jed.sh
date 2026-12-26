#!/usr/bin/env bash
#SBATCH --job-name=rga-geos
#SBATCH --account=master
#SBATCH --qos=academic
#SBATCH --partition=academic
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=32G
#SBATCH --time=10:00:00
#SBATCH --array=0-224%32
#SBATCH --output=results/logs/slurm_rga_geos_%A_%a.out
#SBATCH --error=results/logs/slurm_rga_geos_%A_%a.err

set -euo pipefail

WORKDIR="${SLURM_SUBMIT_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)}"
cd "${WORKDIR}"
mkdir -p results/logs results/resistancega_geos_lopo/tasks

export RGA_ENV_DIR="${RGA_ENV_DIR:-$(cd "${WORKDIR}/.." && pwd)/.rga_env/env}"
export JAX_PLATFORMS=cpu
export XLA_PYTHON_CLIENT_PREALLOCATE=false

PYTHON_BIN="${WORKDIR}/.venv/bin/python"

if [[ -z "${SLURM_ARRAY_TASK_ID:-}" ]]; then
  if command -v sbatch >/dev/null 2>&1 && [[ -z "${SLURM_JOB_ID:-}" ]]; then
    echo "Submitting 225 4-band ResistanceGA2-GEOS LOPO tasks (16 CPU/task) on Jed..."
    sbatch "$0"
    echo "Check status with: squeue -u ${USER}"
    echo "Aggregate when done with: ${PYTHON_BIN} results/resistancega_geos_lopo/scripts/aggregate_rga_lopo.py"
    exit 0
  else
    for tid in $(seq 0 224); do
      "${PYTHON_BIN}" results/resistancega_geos_lopo/scripts/run_rga_lopo_task.py --task-id "${tid}" --ncores "${SLURM_CPUS_PER_TASK:-16}"
    done
    exit 0
  fi
fi

TASK_ID="${SLURM_ARRAY_TASK_ID}"
"${PYTHON_BIN}" results/resistancega_geos_lopo/scripts/run_rga_lopo_task.py --task-id "${TASK_ID}" --ncores "${SLURM_CPUS_PER_TASK:-16}"
