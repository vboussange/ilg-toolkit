#!/usr/bin/env bash
#SBATCH --job-name=ilg-reg-ae
#SBATCH --partition=gpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --gres=gpu:1
#SBATCH --time=02:00:00
#SBATCH --array=0-13
#SBATCH --output=/scratch/izar/adelfio/ilg-toolkit/results/logs/slurm_reg_ae_%A_%a.out
#SBATCH --error=/scratch/izar/adelfio/ilg-toolkit/results/logs/slurm_reg_ae_%A_%a.err

set -euo pipefail

cd /scratch/izar/adelfio/ilg-toolkit
mkdir -p results/logs results/reg_sweep_alphaearth
export UV_LINK_MODE=copy
export XLA_PYTHON_CLIENT_PREALLOCATE=false

# Studio della regolarizzazione sigma_w (RidgePenalty prior_sd) su Log-Linear con feature AlphaEarth (64 canali) in LOPO:
#   0..6:  Wade    con sigma_w in {0.25, 0.5, 0.75, 1.0, 1.5, 2.0, 3.0}
#   7..13: Antunes con sigma_w in {0.25, 0.5, 0.75, 1.0, 1.5, 2.0, 3.0}
EXPERIMENTS=(
  "--dataset wade    --model loglinear --features alphaearth --split lopo --pooling single --no-grounded --no-sat-head --coeff-prior-sd 0.25 --output-dir results/reg_sweep_alphaearth/wade_sd0.25"
  "--dataset wade    --model loglinear --features alphaearth --split lopo --pooling single --no-grounded --no-sat-head --coeff-prior-sd 0.5  --output-dir results/reg_sweep_alphaearth/wade_sd0.5"
  "--dataset wade    --model loglinear --features alphaearth --split lopo --pooling single --no-grounded --no-sat-head --coeff-prior-sd 0.75 --output-dir results/reg_sweep_alphaearth/wade_sd0.75"
  "--dataset wade    --model loglinear --features alphaearth --split lopo --pooling single --no-grounded --no-sat-head --coeff-prior-sd 1.0  --output-dir results/reg_sweep_alphaearth/wade_sd1.0"
  "--dataset wade    --model loglinear --features alphaearth --split lopo --pooling single --no-grounded --no-sat-head --coeff-prior-sd 1.5  --output-dir results/reg_sweep_alphaearth/wade_sd1.5"
  "--dataset wade    --model loglinear --features alphaearth --split lopo --pooling single --no-grounded --no-sat-head --coeff-prior-sd 2.0  --output-dir results/reg_sweep_alphaearth/wade_sd2.0"
  "--dataset wade    --model loglinear --features alphaearth --split lopo --pooling single --no-grounded --no-sat-head --coeff-prior-sd 3.0  --output-dir results/reg_sweep_alphaearth/wade_sd3.0"
  "--dataset antunes --model loglinear --features alphaearth --split lopo --pooling single --no-grounded --no-sat-head --coeff-prior-sd 0.25 --output-dir results/reg_sweep_alphaearth/antunes_sd0.25"
  "--dataset antunes --model loglinear --features alphaearth --split lopo --pooling single --no-grounded --no-sat-head --coeff-prior-sd 0.5  --output-dir results/reg_sweep_alphaearth/antunes_sd0.5"
  "--dataset antunes --model loglinear --features alphaearth --split lopo --pooling single --no-grounded --no-sat-head --coeff-prior-sd 0.75 --output-dir results/reg_sweep_alphaearth/antunes_sd0.75"
  "--dataset antunes --model loglinear --features alphaearth --split lopo --pooling single --no-grounded --no-sat-head --coeff-prior-sd 1.0  --output-dir results/reg_sweep_alphaearth/antunes_sd1.0"
  "--dataset antunes --model loglinear --features alphaearth --split lopo --pooling single --no-grounded --no-sat-head --coeff-prior-sd 1.5  --output-dir results/reg_sweep_alphaearth/antunes_sd1.5"
  "--dataset antunes --model loglinear --features alphaearth --split lopo --pooling single --no-grounded --no-sat-head --coeff-prior-sd 2.0  --output-dir results/reg_sweep_alphaearth/antunes_sd2.0"
  "--dataset antunes --model loglinear --features alphaearth --split lopo --pooling single --no-grounded --no-sat-head --coeff-prior-sd 3.0  --output-dir results/reg_sweep_alphaearth/antunes_sd3.0"
)

if [[ -z "${SLURM_ARRAY_TASK_ID:-}" ]]; then
  if command -v sbatch >/dev/null 2>&1 && [[ -z "${SLURM_JOB_ID:-}" ]]; then
    echo "Sottometto i 14 esperimenti dello sweep su sigma_w (AlphaEarth Log-Linear) a SLURM..."
    sbatch "$0"
    echo "Controlla lo stato con: squeue -u $USER"
    echo "A fine sweep aggrega i risultati con: .venv/bin/python summarize_regularization.py --sweep-dir results/reg_sweep_alphaearth"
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
echo "=== SLURM AlphaEarth Reg Sweep Task ${TASK_ID} su $(hostname) | Args: ${ARGS} ==="
uv run --no-sync python loop_wade.py ${ARGS}
