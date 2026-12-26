#!/usr/bin/env bash
#SBATCH --job-name=ilg-ll-bnd
#SBATCH --partition=gpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --gres=gpu:1
#SBATCH --time=04:00:00
#SBATCH --array=0-8
#SBATCH --output=/scratch/izar/adelfio/ilg-toolkit/results/logs/slurm_ll_bnd_%A_%a.out
#SBATCH --error=/scratch/izar/adelfio/ilg-toolkit/results/logs/slurm_ll_bnd_%A_%a.err

set -euo pipefail

cd /scratch/izar/adelfio/ilg-toolkit
mkdir -p results/logs results/reg_sweep_multi_evounit_loglinear
export UV_LINK_MODE=copy
export XLA_PYTHON_CLIENT_PREALLOCATE=false

# Estensione ai bordi dello sweep Log-Linear Multi-Pooling (--pool-by evo_unit):
#   0..2: wade_geo      | sigma_w in {4.0, 5.0, 7.0}, --steps 800
#   3..5: wade_ae       | sigma_w in {4.0, 5.0, 7.0}, --steps 800
#   6..8: antunes_ae    | sigma_w in {0.25, 0.35, 0.4}, --steps 400
EXPERIMENTS=(
  "--dataset wade    --model loglinear --features geo        --split lopo --pooling multi --pool-by evo_unit --steps 800 --no-grounded --no-sat-head --coeff-prior-sd 4.0  --output-dir results/reg_sweep_multi_evounit_loglinear/wade_geo_sd4.0"
  "--dataset wade    --model loglinear --features geo        --split lopo --pooling multi --pool-by evo_unit --steps 800 --no-grounded --no-sat-head --coeff-prior-sd 5.0  --output-dir results/reg_sweep_multi_evounit_loglinear/wade_geo_sd5.0"
  "--dataset wade    --model loglinear --features geo        --split lopo --pooling multi --pool-by evo_unit --steps 800 --no-grounded --no-sat-head --coeff-prior-sd 7.0  --output-dir results/reg_sweep_multi_evounit_loglinear/wade_geo_sd7.0"
  "--dataset wade    --model loglinear --features alphaearth --split lopo --pooling multi --pool-by evo_unit --steps 800 --no-grounded --no-sat-head --coeff-prior-sd 4.0  --output-dir results/reg_sweep_multi_evounit_loglinear/wade_ae_sd4.0"
  "--dataset wade    --model loglinear --features alphaearth --split lopo --pooling multi --pool-by evo_unit --steps 800 --no-grounded --no-sat-head --coeff-prior-sd 5.0  --output-dir results/reg_sweep_multi_evounit_loglinear/wade_ae_sd5.0"
  "--dataset wade    --model loglinear --features alphaearth --split lopo --pooling multi --pool-by evo_unit --steps 800 --no-grounded --no-sat-head --coeff-prior-sd 7.0  --output-dir results/reg_sweep_multi_evounit_loglinear/wade_ae_sd7.0"
  "--dataset antunes --model loglinear --features alphaearth --split lopo --pooling multi --pool-by evo_unit --steps 400 --no-grounded --no-sat-head --coeff-prior-sd 0.25 --output-dir results/reg_sweep_multi_evounit_loglinear/antunes_ae_sd0.25"
  "--dataset antunes --model loglinear --features alphaearth --split lopo --pooling multi --pool-by evo_unit --steps 400 --no-grounded --no-sat-head --coeff-prior-sd 0.35 --output-dir results/reg_sweep_multi_evounit_loglinear/antunes_ae_sd0.35"
  "--dataset antunes --model loglinear --features alphaearth --split lopo --pooling multi --pool-by evo_unit --steps 400 --no-grounded --no-sat-head --coeff-prior-sd 0.4  --output-dir results/reg_sweep_multi_evounit_loglinear/antunes_ae_sd0.4"
)

if [[ -z "${SLURM_ARRAY_TASK_ID:-}" ]]; then
  if command -v sbatch >/dev/null 2>&1 && [[ -z "${SLURM_JOB_ID:-}" ]]; then
    echo "Sottometto i 9 task di estensione sweep Log-Linear Multi-Pooling a SLURM..."
    sbatch "$0"
    echo "Controlla lo stato con: squeue -u $USER"
    echo "Al termine aggrega con: .venv/bin/python summarize_regularization.py --sweep-dir results/reg_sweep_multi_evounit_loglinear"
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
echo "=== SLURM Log-Linear Bounds Task ${TASK_ID} su $(hostname) | Args: ${ARGS} ==="
uv run --no-sync python loop_wade.py ${ARGS}
