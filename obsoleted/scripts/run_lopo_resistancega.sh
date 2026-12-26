#!/usr/bin/env bash
#SBATCH --job-name=rga-lopo
#SBATCH --partition=gpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=32G
#SBATCH --gres=gpu:1
#SBATCH --time=08:00:00
#SBATCH --array=0-224%16
#SBATCH --output=/scratch/izar/adelfio/ilg-toolkit/results/logs/slurm_rga_%A_%a.out
#SBATCH --error=/scratch/izar/adelfio/ilg-toolkit/results/logs/slurm_rga_%A_%a.err

set -euo pipefail

cd /scratch/izar/adelfio/ilg-toolkit
mkdir -p results/logs results/resistancega_lopo/tasks
export XLA_PYTHON_CLIENT_PREALLOCATE=false

if [[ -z "${SLURM_ARRAY_TASK_ID:-}" ]]; then
  if command -v sbatch >/dev/null 2>&1 && [[ -z "${SLURM_JOB_ID:-}" ]]; then
    echo "Sottometto i 225 task LOPO di ResistanceGA2 (Wade 0..67 + Antunes 68..224, 16 CPU/task) a SLURM..."
    sbatch "$0"
    echo "Controlla lo stato con: squeue -u $USER"
    echo "Al termine aggrega con: .venv/bin/python results/resistancega_lopo/scripts/aggregate_rga_lopo.py"
    exit 0
  else
    for tid in $(seq 0 224); do
      .venv/bin/python results/resistancega_lopo/scripts/run_rga_lopo_task.py --task-id "${tid}" --ncores "${SLURM_CPUS_PER_TASK:-16}"
    done
    exit 0
  fi
fi

TASK_ID="${SLURM_ARRAY_TASK_ID}"
.venv/bin/python results/resistancega_lopo/scripts/run_rga_lopo_task.py --task-id "${TASK_ID}" --ncores "${SLURM_CPUS_PER_TASK:-16}"
