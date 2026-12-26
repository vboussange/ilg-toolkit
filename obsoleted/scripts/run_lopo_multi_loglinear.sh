#!/usr/bin/env bash
#SBATCH --job-name=ilg-ll-multi
#SBATCH --partition=gpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --gres=gpu:1
#SBATCH --time=03:00:00
#SBATCH --array=0-15
#SBATCH --output=/scratch/izar/adelfio/ilg-toolkit/results/logs/slurm_ll_multi_%A_%a.out
#SBATCH --error=/scratch/izar/adelfio/ilg-toolkit/results/logs/slurm_ll_multi_%A_%a.err

set -euo pipefail

cd /scratch/izar/adelfio/ilg-toolkit
mkdir -p results/logs results/reg_sweep_multi_loglinear
export UV_LINK_MODE=copy
export XLA_PYTHON_CLIENT_PREALLOCATE=false

# LOPO Multi-Pooling (pesi w condivisi tra regioni della stessa specie, MLPE per regione) su Log-Linear:
#   0..3:   Wade    | geo        | sigma_w in {0.5, 1.0, 1.5, 3.0}
#   4..7:   Wade    | alphaearth | sigma_w in {0.5, 1.0, 1.5, 3.0}
#   8..11:  Antunes | geo        | sigma_w in {0.5, 1.0, 1.5, 3.0}
#   12..15: Antunes | alphaearth | sigma_w in {0.5, 1.0, 1.5, 3.0}
EXPERIMENTS=(
  "--dataset wade    --model loglinear --features geo        --split lopo --pooling multi --pool-by species --steps 400 --no-grounded --no-sat-head --coeff-prior-sd 0.5 --output-dir results/reg_sweep_multi_loglinear/wade_geo_sd0.5"
  "--dataset wade    --model loglinear --features geo        --split lopo --pooling multi --pool-by species --steps 400 --no-grounded --no-sat-head --coeff-prior-sd 1.0 --output-dir results/reg_sweep_multi_loglinear/wade_geo_sd1.0"
  "--dataset wade    --model loglinear --features geo        --split lopo --pooling multi --pool-by species --steps 400 --no-grounded --no-sat-head --coeff-prior-sd 1.5 --output-dir results/reg_sweep_multi_loglinear/wade_geo_sd1.5"
  "--dataset wade    --model loglinear --features geo        --split lopo --pooling multi --pool-by species --steps 400 --no-grounded --no-sat-head --coeff-prior-sd 3.0 --output-dir results/reg_sweep_multi_loglinear/wade_geo_sd3.0"
  "--dataset wade    --model loglinear --features alphaearth --split lopo --pooling multi --pool-by species --steps 400 --no-grounded --no-sat-head --coeff-prior-sd 0.5 --output-dir results/reg_sweep_multi_loglinear/wade_ae_sd0.5"
  "--dataset wade    --model loglinear --features alphaearth --split lopo --pooling multi --pool-by species --steps 400 --no-grounded --no-sat-head --coeff-prior-sd 1.0 --output-dir results/reg_sweep_multi_loglinear/wade_ae_sd1.0"
  "--dataset wade    --model loglinear --features alphaearth --split lopo --pooling multi --pool-by species --steps 400 --no-grounded --no-sat-head --coeff-prior-sd 1.5 --output-dir results/reg_sweep_multi_loglinear/wade_ae_sd1.5"
  "--dataset wade    --model loglinear --features alphaearth --split lopo --pooling multi --pool-by species --steps 400 --no-grounded --no-sat-head --coeff-prior-sd 3.0 --output-dir results/reg_sweep_multi_loglinear/wade_ae_sd3.0"
  "--dataset antunes --model loglinear --features geo        --split lopo --pooling multi --pool-by species --steps 400 --no-grounded --no-sat-head --coeff-prior-sd 0.5 --output-dir results/reg_sweep_multi_loglinear/antunes_geo_sd0.5"
  "--dataset antunes --model loglinear --features geo        --split lopo --pooling multi --pool-by species --steps 400 --no-grounded --no-sat-head --coeff-prior-sd 1.0 --output-dir results/reg_sweep_multi_loglinear/antunes_geo_sd1.0"
  "--dataset antunes --model loglinear --features geo        --split lopo --pooling multi --pool-by species --steps 400 --no-grounded --no-sat-head --coeff-prior-sd 1.5 --output-dir results/reg_sweep_multi_loglinear/antunes_geo_sd1.5"
  "--dataset antunes --model loglinear --features geo        --split lopo --pooling multi --pool-by species --steps 400 --no-grounded --no-sat-head --coeff-prior-sd 3.0 --output-dir results/reg_sweep_multi_loglinear/antunes_geo_sd3.0"
  "--dataset antunes --model loglinear --features alphaearth --split lopo --pooling multi --pool-by species --steps 400 --no-grounded --no-sat-head --coeff-prior-sd 0.5 --output-dir results/reg_sweep_multi_loglinear/antunes_ae_sd0.5"
  "--dataset antunes --model loglinear --features alphaearth --split lopo --pooling multi --pool-by species --steps 400 --no-grounded --no-sat-head --coeff-prior-sd 1.0 --output-dir results/reg_sweep_multi_loglinear/antunes_ae_sd1.0"
  "--dataset antunes --model loglinear --features alphaearth --split lopo --pooling multi --pool-by species --steps 400 --no-grounded --no-sat-head --coeff-prior-sd 1.5 --output-dir results/reg_sweep_multi_loglinear/antunes_ae_sd1.5"
  "--dataset antunes --model loglinear --features alphaearth --split lopo --pooling multi --pool-by species --steps 400 --no-grounded --no-sat-head --coeff-prior-sd 3.0 --output-dir results/reg_sweep_multi_loglinear/antunes_ae_sd3.0"
)

if [[ -z "${SLURM_ARRAY_TASK_ID:-}" ]]; then
  if command -v sbatch >/dev/null 2>&1 && [[ -z "${SLURM_JOB_ID:-}" ]]; then
    echo "Sottometto i 16 esperimenti LOPO Multi-Pooling Log-Linear a SLURM..."
    sbatch "$0"
    echo "Controlla lo stato con: squeue -u $USER"
    echo "A fine sweep aggrega con: .venv/bin/python summarize_regularization.py --sweep-dir results/reg_sweep_multi_loglinear"
    exit 0
  else
    for idx in "${!EXPERIMENTS[@]}"; do
      echo "=== Avvio esperimento [$idx]: ${EXPERIMENTS[$idx]} ==="
      uv run --no-sync python loop_wade.py ${EXPERIMENTS[$idx]}
    done
    exit 0
  fi
fi

TASK_ID="${SLURM_ARRAY_TASK_ID}"
ARGS="${EXPERIMENTS[$TASK_ID]}"
echo "=== SLURM LOPO Multi Log-Linear Task ${TASK_ID} su $(hostname) | Args: ${ARGS} ==="
uv run --no-sync python loop_wade.py ${ARGS}
