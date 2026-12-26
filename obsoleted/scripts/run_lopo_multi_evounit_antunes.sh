#!/usr/bin/env bash
#SBATCH --job-name=ilg-ll-evo
#SBATCH --partition=gpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --gres=gpu:1
#SBATCH --time=03:00:00
#SBATCH --array=0-7
#SBATCH --output=/scratch/izar/adelfio/ilg-toolkit/results/logs/slurm_ll_evo_%A_%a.out
#SBATCH --error=/scratch/izar/adelfio/ilg-toolkit/results/logs/slurm_ll_evo_%A_%a.err

set -euo pipefail

cd /scratch/izar/adelfio/ilg-toolkit
mkdir -p results/logs results/reg_sweep_multi_evounit_loglinear
export UV_LINK_MODE=copy
export XLA_PYTHON_CLIENT_PREALLOCATE=false

# Antunes LOPO Multi-Pooling raggruppato per evo_unit (Lm, Lvv={D_Lv,S_Lv,T_Lv}, Lva={LU_Lv}), Log-Linear:
#   0..3: geo        | sigma_w in {0.5, 1.0, 1.5, 3.0}
#   4..7: alphaearth | sigma_w in {0.5, 1.0, 1.5, 3.0}
EXPERIMENTS=(
  "--dataset antunes --model loglinear --features geo        --split lopo --pooling multi --pool-by evo_unit --steps 400 --no-grounded --no-sat-head --coeff-prior-sd 0.5 --output-dir results/reg_sweep_multi_evounit_loglinear/antunes_geo_sd0.5"
  "--dataset antunes --model loglinear --features geo        --split lopo --pooling multi --pool-by evo_unit --steps 400 --no-grounded --no-sat-head --coeff-prior-sd 1.0 --output-dir results/reg_sweep_multi_evounit_loglinear/antunes_geo_sd1.0"
  "--dataset antunes --model loglinear --features geo        --split lopo --pooling multi --pool-by evo_unit --steps 400 --no-grounded --no-sat-head --coeff-prior-sd 1.5 --output-dir results/reg_sweep_multi_evounit_loglinear/antunes_geo_sd1.5"
  "--dataset antunes --model loglinear --features geo        --split lopo --pooling multi --pool-by evo_unit --steps 400 --no-grounded --no-sat-head --coeff-prior-sd 3.0 --output-dir results/reg_sweep_multi_evounit_loglinear/antunes_geo_sd3.0"
  "--dataset antunes --model loglinear --features alphaearth --split lopo --pooling multi --pool-by evo_unit --steps 400 --no-grounded --no-sat-head --coeff-prior-sd 0.5 --output-dir results/reg_sweep_multi_evounit_loglinear/antunes_ae_sd0.5"
  "--dataset antunes --model loglinear --features alphaearth --split lopo --pooling multi --pool-by evo_unit --steps 400 --no-grounded --no-sat-head --coeff-prior-sd 1.0 --output-dir results/reg_sweep_multi_evounit_loglinear/antunes_ae_sd1.0"
  "--dataset antunes --model loglinear --features alphaearth --split lopo --pooling multi --pool-by evo_unit --steps 400 --no-grounded --no-sat-head --coeff-prior-sd 1.5 --output-dir results/reg_sweep_multi_evounit_loglinear/antunes_ae_sd1.5"
  "--dataset antunes --model loglinear --features alphaearth --split lopo --pooling multi --pool-by evo_unit --steps 400 --no-grounded --no-sat-head --coeff-prior-sd 3.0 --output-dir results/reg_sweep_multi_evounit_loglinear/antunes_ae_sd3.0"
)

if [[ -z "${SLURM_ARRAY_TASK_ID:-}" ]]; then
  if command -v sbatch >/dev/null 2>&1 && [[ -z "${SLURM_JOB_ID:-}" ]]; then
    echo "Sottometto gli 8 esperimenti Antunes LOPO Multi-Pooling (evo_unit) a SLURM..."
    sbatch "$0"
    echo "Controlla lo stato con: squeue -u $USER"
    echo "A fine sweep aggrega con: .venv/bin/python summarize_regularization.py --sweep-dir results/reg_sweep_multi_evounit_loglinear"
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
echo "=== SLURM Antunes LOPO Multi (evo_unit) Log-Linear Task ${TASK_ID} su $(hostname) | Args: ${ARGS} ==="
uv run --no-sync python loop_wade.py ${ARGS}
