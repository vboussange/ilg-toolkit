#!/usr/bin/env bash
#SBATCH --job-name=ilg-resmlp2
#SBATCH --partition=gpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=48G
#SBATCH --gres=gpu:1
#SBATCH --time=08:00:00
#SBATCH --array=0-3
#SBATCH --output=/scratch/izar/adelfio/ilg-toolkit/results/logs/slurm_resmlp2_%A_%a.out
#SBATCH --error=/scratch/izar/adelfio/ilg-toolkit/results/logs/slurm_resmlp2_%A_%a.err

set -euo pipefail

cd /scratch/izar/adelfio/ilg-toolkit
mkdir -p results/logs results/residual_mlp_lopo
export XLA_PYTHON_CLIENT_PREALLOCATE=false
export MPLCONFIGDIR="/tmp/mpl_cache_${SLURM_JOB_ID:-0}_${SLURM_ARRAY_TASK_ID:-0}"
PYTHON="/scratch/izar/adelfio/ilg-toolkit/.venv/bin/python"

# Wade Pooled h=16 con sigma_mlp ASSOLUTO piccolo (0.75, 1.5), come quelli che hanno funzionato su Antunes.
EXPERIMENTS=(
  "--dataset wade --model mlp --features geo --split lopo --pooling multi --pool-by evo_unit --steps 800 --no-grounded --no-sat-head --coeff-prior-sd 7.0 --mlp-hidden-dim 16 --mlp-prior-sd 0.75 --overwrite --output-dir results/residual_mlp_lopo/wade_geo_pooled_h16_lsd7.0_msd0.75"
  "--dataset wade --model mlp --features geo --split lopo --pooling multi --pool-by evo_unit --steps 800 --no-grounded --no-sat-head --coeff-prior-sd 7.0 --mlp-hidden-dim 16 --mlp-prior-sd 1.5 --overwrite --output-dir results/residual_mlp_lopo/wade_geo_pooled_h16_lsd7.0_msd1.5"
  "--dataset wade --model mlp --features alphaearth --split lopo --pooling multi --pool-by evo_unit --steps 800 --no-grounded --no-sat-head --coeff-prior-sd 3.0 --mlp-hidden-dim 16 --mlp-prior-sd 0.75 --overwrite --output-dir results/residual_mlp_lopo/wade_ae_pooled_h16_lsd3.0_msd0.75"
  "--dataset wade --model mlp --features alphaearth --split lopo --pooling multi --pool-by evo_unit --steps 800 --no-grounded --no-sat-head --coeff-prior-sd 3.0 --mlp-hidden-dim 16 --mlp-prior-sd 1.5 --overwrite --output-dir results/residual_mlp_lopo/wade_ae_pooled_h16_lsd3.0_msd1.5"
)

TASK_ID="${SLURM_ARRAY_TASK_ID}"
ARGS="${EXPERIMENTS[$TASK_ID]}"
echo "=== SLURM ResidualMLP v2 Task ${TASK_ID} su $(hostname) | Args: ${ARGS} ==="
"${PYTHON}" -u loop_wade.py ${ARGS}
