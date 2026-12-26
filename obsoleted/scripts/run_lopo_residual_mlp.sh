#!/usr/bin/env bash
#SBATCH --job-name=ilg-resmlp
#SBATCH --partition=gpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=48G
#SBATCH --gres=gpu:1
#SBATCH --time=04:00:00
#SBATCH --array=0-23
#SBATCH --output=/scratch/izar/adelfio/ilg-toolkit/results/logs/slurm_resmlp_%A_%a.out
#SBATCH --error=/scratch/izar/adelfio/ilg-toolkit/results/logs/slurm_resmlp_%A_%a.err

set -euo pipefail

cd /scratch/izar/adelfio/ilg-toolkit
mkdir -p results/logs results/residual_mlp_lopo
export XLA_PYTHON_CLIENT_PREALLOCATE=false
export MPLCONFIGDIR="/tmp/mpl_cache_${SLURM_JOB_ID:-0}_${SLURM_ARRAY_TASK_ID:-0}"
PYTHON="/scratch/izar/adelfio/ilg-toolkit/.venv/bin/python"

# 24 esperimenti LOPO ResidualMLPConductance (connessione residuale log-linear + 2-layer SiLU MLP):
#   0..3   : Wade    Geo        Single          (sigma_lin=3.0, steps=400) | h in {16,64} x sigma_mlp in {3.0, 4.5}
#   4..7   : Wade    Geo        Pooled evo_unit (sigma_lin=7.0, steps=800) | h in {16,64} x sigma_mlp in {7.0, 10.5}
#   8..11  : Wade    AlphaEarth Pooled evo_unit (sigma_lin=3.0, steps=800) | h in {16,64} x sigma_mlp in {3.0, 4.5}
#   12..15 : Antunes Geo        Single          (sigma_lin=1.5, steps=400) | h in {16,64} x sigma_mlp in {1.5, 2.25}
#   16..19 : Antunes Geo        Pooled evo_unit (sigma_lin=1.0, steps=400) | h in {16,64} x sigma_mlp in {1.0, 1.5}
#   20..23 : Antunes AlphaEarth Pooled evo_unit (sigma_lin=0.5, steps=400) | h in {16,64} x sigma_mlp in {0.5, 0.75}
EXPERIMENTS=(
  # --- Wade Geo Single ---
  "--dataset wade --model mlp --features geo --split lopo --pooling single --steps 400 --no-grounded --no-sat-head --coeff-prior-sd 3.0 --mlp-hidden-dim 16 --mlp-prior-sd 3.0 --overwrite --output-dir results/residual_mlp_lopo/wade_geo_single_h16_lsd3.0_msd3.0"
  "--dataset wade --model mlp --features geo --split lopo --pooling single --steps 400 --no-grounded --no-sat-head --coeff-prior-sd 3.0 --mlp-hidden-dim 16 --mlp-prior-sd 4.5 --overwrite --output-dir results/residual_mlp_lopo/wade_geo_single_h16_lsd3.0_msd4.5"
  "--dataset wade --model mlp --features geo --split lopo --pooling single --steps 400 --no-grounded --no-sat-head --coeff-prior-sd 3.0 --mlp-hidden-dim 64 --mlp-prior-sd 3.0 --overwrite --output-dir results/residual_mlp_lopo/wade_geo_single_h64_lsd3.0_msd3.0"
  "--dataset wade --model mlp --features geo --split lopo --pooling single --steps 400 --no-grounded --no-sat-head --coeff-prior-sd 3.0 --mlp-hidden-dim 64 --mlp-prior-sd 4.5 --overwrite --output-dir results/residual_mlp_lopo/wade_geo_single_h64_lsd3.0_msd4.5"

  # --- Wade Geo Pooled ---
  "--dataset wade --model mlp --features geo --split lopo --pooling multi --pool-by evo_unit --steps 800 --no-grounded --no-sat-head --coeff-prior-sd 7.0 --mlp-hidden-dim 16 --mlp-prior-sd 7.0 --overwrite --output-dir results/residual_mlp_lopo/wade_geo_pooled_h16_lsd7.0_msd7.0"
  "--dataset wade --model mlp --features geo --split lopo --pooling multi --pool-by evo_unit --steps 800 --no-grounded --no-sat-head --coeff-prior-sd 7.0 --mlp-hidden-dim 16 --mlp-prior-sd 10.5 --overwrite --output-dir results/residual_mlp_lopo/wade_geo_pooled_h16_lsd7.0_msd10.5"
  "--dataset wade --model mlp --features geo --split lopo --pooling multi --pool-by evo_unit --steps 800 --no-grounded --no-sat-head --coeff-prior-sd 7.0 --mlp-hidden-dim 64 --mlp-prior-sd 7.0 --overwrite --output-dir results/residual_mlp_lopo/wade_geo_pooled_h64_lsd7.0_msd7.0"
  "--dataset wade --model mlp --features geo --split lopo --pooling multi --pool-by evo_unit --steps 800 --no-grounded --no-sat-head --coeff-prior-sd 7.0 --mlp-hidden-dim 64 --mlp-prior-sd 10.5 --overwrite --output-dir results/residual_mlp_lopo/wade_geo_pooled_h64_lsd7.0_msd10.5"

  # --- Wade AlphaEarth Pooled ---
  "--dataset wade --model mlp --features alphaearth --split lopo --pooling multi --pool-by evo_unit --steps 800 --no-grounded --no-sat-head --coeff-prior-sd 3.0 --mlp-hidden-dim 16 --mlp-prior-sd 3.0 --overwrite --output-dir results/residual_mlp_lopo/wade_ae_pooled_h16_lsd3.0_msd3.0"
  "--dataset wade --model mlp --features alphaearth --split lopo --pooling multi --pool-by evo_unit --steps 800 --no-grounded --no-sat-head --coeff-prior-sd 3.0 --mlp-hidden-dim 16 --mlp-prior-sd 4.5 --overwrite --output-dir results/residual_mlp_lopo/wade_ae_pooled_h16_lsd3.0_msd4.5"
  "--dataset wade --model mlp --features alphaearth --split lopo --pooling multi --pool-by evo_unit --steps 800 --no-grounded --no-sat-head --coeff-prior-sd 3.0 --mlp-hidden-dim 64 --mlp-prior-sd 3.0 --overwrite --output-dir results/residual_mlp_lopo/wade_ae_pooled_h64_lsd3.0_msd3.0"
  "--dataset wade --model mlp --features alphaearth --split lopo --pooling multi --pool-by evo_unit --steps 800 --no-grounded --no-sat-head --coeff-prior-sd 3.0 --mlp-hidden-dim 64 --mlp-prior-sd 4.5 --overwrite --output-dir results/residual_mlp_lopo/wade_ae_pooled_h64_lsd3.0_msd4.5"

  # --- Antunes Geo Single ---
  "--dataset antunes --model mlp --features geo --split lopo --pooling single --steps 400 --no-grounded --no-sat-head --coeff-prior-sd 1.5 --mlp-hidden-dim 16 --mlp-prior-sd 1.5 --overwrite --output-dir results/residual_mlp_lopo/antunes_geo_single_h16_lsd1.5_msd1.5"
  "--dataset antunes --model mlp --features geo --split lopo --pooling single --steps 400 --no-grounded --no-sat-head --coeff-prior-sd 1.5 --mlp-hidden-dim 16 --mlp-prior-sd 2.25 --overwrite --output-dir results/residual_mlp_lopo/antunes_geo_single_h16_lsd1.5_msd2.25"
  "--dataset antunes --model mlp --features geo --split lopo --pooling single --steps 400 --no-grounded --no-sat-head --coeff-prior-sd 1.5 --mlp-hidden-dim 64 --mlp-prior-sd 1.5 --overwrite --output-dir results/residual_mlp_lopo/antunes_geo_single_h64_lsd1.5_msd1.5"
  "--dataset antunes --model mlp --features geo --split lopo --pooling single --steps 400 --no-grounded --no-sat-head --coeff-prior-sd 1.5 --mlp-hidden-dim 64 --mlp-prior-sd 2.25 --overwrite --output-dir results/residual_mlp_lopo/antunes_geo_single_h64_lsd1.5_msd2.25"

  # --- Antunes Geo Pooled (evo_unit) ---
  "--dataset antunes --model mlp --features geo --split lopo --pooling multi --pool-by evo_unit --steps 400 --no-grounded --no-sat-head --coeff-prior-sd 1.0 --mlp-hidden-dim 16 --mlp-prior-sd 1.0 --overwrite --output-dir results/residual_mlp_lopo/antunes_geo_pooled_h16_lsd1.0_msd1.0"
  "--dataset antunes --model mlp --features geo --split lopo --pooling multi --pool-by evo_unit --steps 400 --no-grounded --no-sat-head --coeff-prior-sd 1.0 --mlp-hidden-dim 16 --mlp-prior-sd 1.5 --overwrite --output-dir results/residual_mlp_lopo/antunes_geo_pooled_h16_lsd1.0_msd1.5"
  "--dataset antunes --model mlp --features geo --split lopo --pooling multi --pool-by evo_unit --steps 400 --no-grounded --no-sat-head --coeff-prior-sd 1.0 --mlp-hidden-dim 64 --mlp-prior-sd 1.0 --overwrite --output-dir results/residual_mlp_lopo/antunes_geo_pooled_h64_lsd1.0_msd1.0"
  "--dataset antunes --model mlp --features geo --split lopo --pooling multi --pool-by evo_unit --steps 400 --no-grounded --no-sat-head --coeff-prior-sd 1.0 --mlp-hidden-dim 64 --mlp-prior-sd 1.5 --overwrite --output-dir results/residual_mlp_lopo/antunes_geo_pooled_h64_lsd1.0_msd1.5"

  # --- Antunes AlphaEarth Pooled (evo_unit) ---
  "--dataset antunes --model mlp --features alphaearth --split lopo --pooling multi --pool-by evo_unit --steps 400 --no-grounded --no-sat-head --coeff-prior-sd 0.5 --mlp-hidden-dim 16 --mlp-prior-sd 0.5 --overwrite --output-dir results/residual_mlp_lopo/antunes_ae_pooled_h16_lsd0.5_msd0.5"
  "--dataset antunes --model mlp --features alphaearth --split lopo --pooling multi --pool-by evo_unit --steps 400 --no-grounded --no-sat-head --coeff-prior-sd 0.5 --mlp-hidden-dim 16 --mlp-prior-sd 0.75 --overwrite --output-dir results/residual_mlp_lopo/antunes_ae_pooled_h16_lsd0.5_msd0.75"
  "--dataset antunes --model mlp --features alphaearth --split lopo --pooling multi --pool-by evo_unit --steps 400 --no-grounded --no-sat-head --coeff-prior-sd 0.5 --mlp-hidden-dim 64 --mlp-prior-sd 0.5 --overwrite --output-dir results/residual_mlp_lopo/antunes_ae_pooled_h64_lsd0.5_msd0.5"
  "--dataset antunes --model mlp --features alphaearth --split lopo --pooling multi --pool-by evo_unit --steps 400 --no-grounded --no-sat-head --coeff-prior-sd 0.5 --mlp-hidden-dim 64 --mlp-prior-sd 0.75 --overwrite --output-dir results/residual_mlp_lopo/antunes_ae_pooled_h64_lsd0.5_msd0.75"
)

if [[ -z "${SLURM_ARRAY_TASK_ID:-}" ]]; then
  if command -v sbatch >/dev/null 2>&1 && [[ -z "${SLURM_JOB_ID:-}" ]]; then
    echo "Sottometto i 24 esperimenti LOPO ResidualMLPConductance su GPU via SLURM..."
    sbatch "$0"
    exit 0
  else
    for idx in "${!EXPERIMENTS[@]}"; do
      echo "=== Avvio esperimento [$idx]: ${EXPERIMENTS[$idx]} ==="
      "${PYTHON}" -u loop_wade.py ${EXPERIMENTS[$idx]}
    done
    exit 0
  fi
fi

TASK_ID="${SLURM_ARRAY_TASK_ID}"
ARGS="${EXPERIMENTS[$TASK_ID]}"
echo "=== SLURM ResidualMLP Task ${TASK_ID} su $(hostname) | Args: ${ARGS} ==="
"${PYTHON}" -u loop_wade.py ${ARGS}
