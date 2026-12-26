#!/usr/bin/env bash
#SBATCH --job-name=ilg-mcnn
#SBATCH --partition=gpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=48G
#SBATCH --gres=gpu:1
#SBATCH --time=08:00:00
#SBATCH --array=0-15
#SBATCH --output=/scratch/izar/adelfio/ilg-toolkit/results/logs/slurm_microcnn_%A_%a.out
#SBATCH --error=/scratch/izar/adelfio/ilg-toolkit/results/logs/slurm_microcnn_%A_%a.err

set -euo pipefail

cd /scratch/izar/adelfio/ilg-toolkit
mkdir -p results/logs results/micro_cnn_lopo
export XLA_PYTHON_CLIENT_PREALLOCATE=false
export MPLCONFIGDIR="/tmp/mpl_cache_${SLURM_JOB_ID:-0}_${SLURM_ARRAY_TASK_ID:-0}"
PYTHON="/scratch/izar/adelfio/ilg-toolkit/.venv/bin/python"

# 16 esperimenti LOPO Pooled MicroCNNConductance:
# - alpha strettamente regolarizzato: |alpha| < 1.5 via tanh + Ridge prior sigma_alpha = 0.20 centrato in alpha = 0
# - C_bot in {4, 8} x sigma_cnn in {0.35, 0.60}
#   0..3   : Wade    Geo        Pooled evo_unit (sigma_lin=7.0, steps=800)
#   4..7   : Wade    AlphaEarth Pooled evo_unit (sigma_lin=3.0, steps=800)
#   8..11  : Antunes Geo        Pooled evo_unit (sigma_lin=1.0, steps=400)
#   12..15 : Antunes AlphaEarth Pooled evo_unit (sigma_lin=0.5, steps=400)
EXPERIMENTS=(
  # --- Wade Geo Pooled ---
  "--dataset wade --model micro_cnn --features geo --split lopo --pooling multi --pool-by evo_unit --steps 800 --no-grounded --no-sat-head --coeff-prior-sd 7.0 --microcnn-channels 4 --microcnn-prior-sd 0.35 --microcnn-alpha-prior-sd 0.20 --microcnn-alpha-max 1.5 --overwrite --output-dir results/micro_cnn_lopo/wade_geo_pooled_c4_lsd7.0_csd0.35_asd0.2"
  "--dataset wade --model micro_cnn --features geo --split lopo --pooling multi --pool-by evo_unit --steps 800 --no-grounded --no-sat-head --coeff-prior-sd 7.0 --microcnn-channels 4 --microcnn-prior-sd 0.60 --microcnn-alpha-prior-sd 0.20 --microcnn-alpha-max 1.5 --overwrite --output-dir results/micro_cnn_lopo/wade_geo_pooled_c4_lsd7.0_csd0.60_asd0.2"
  "--dataset wade --model micro_cnn --features geo --split lopo --pooling multi --pool-by evo_unit --steps 800 --no-grounded --no-sat-head --coeff-prior-sd 7.0 --microcnn-channels 8 --microcnn-prior-sd 0.35 --microcnn-alpha-prior-sd 0.20 --microcnn-alpha-max 1.5 --overwrite --output-dir results/micro_cnn_lopo/wade_geo_pooled_c8_lsd7.0_csd0.35_asd0.2"
  "--dataset wade --model micro_cnn --features geo --split lopo --pooling multi --pool-by evo_unit --steps 800 --no-grounded --no-sat-head --coeff-prior-sd 7.0 --microcnn-channels 8 --microcnn-prior-sd 0.60 --microcnn-alpha-prior-sd 0.20 --microcnn-alpha-max 1.5 --overwrite --output-dir results/micro_cnn_lopo/wade_geo_pooled_c8_lsd7.0_csd0.60_asd0.2"

  # --- Wade AlphaEarth Pooled ---
  "--dataset wade --model micro_cnn --features alphaearth --split lopo --pooling multi --pool-by evo_unit --steps 800 --no-grounded --no-sat-head --coeff-prior-sd 3.0 --microcnn-channels 4 --microcnn-prior-sd 0.35 --microcnn-alpha-prior-sd 0.20 --microcnn-alpha-max 1.5 --overwrite --output-dir results/micro_cnn_lopo/wade_ae_pooled_c4_lsd3.0_csd0.35_asd0.2"
  "--dataset wade --model micro_cnn --features alphaearth --split lopo --pooling multi --pool-by evo_unit --steps 800 --no-grounded --no-sat-head --coeff-prior-sd 3.0 --microcnn-channels 4 --microcnn-prior-sd 0.60 --microcnn-alpha-prior-sd 0.20 --microcnn-alpha-max 1.5 --overwrite --output-dir results/micro_cnn_lopo/wade_ae_pooled_c4_lsd3.0_csd0.60_asd0.2"
  "--dataset wade --model micro_cnn --features alphaearth --split lopo --pooling multi --pool-by evo_unit --steps 800 --no-grounded --no-sat-head --coeff-prior-sd 3.0 --microcnn-channels 8 --microcnn-prior-sd 0.35 --microcnn-alpha-prior-sd 0.20 --microcnn-alpha-max 1.5 --overwrite --output-dir results/micro_cnn_lopo/wade_ae_pooled_c8_lsd3.0_csd0.35_asd0.2"
  "--dataset wade --model micro_cnn --features alphaearth --split lopo --pooling multi --pool-by evo_unit --steps 800 --no-grounded --no-sat-head --coeff-prior-sd 3.0 --microcnn-channels 8 --microcnn-prior-sd 0.60 --microcnn-alpha-prior-sd 0.20 --microcnn-alpha-max 1.5 --overwrite --output-dir results/micro_cnn_lopo/wade_ae_pooled_c8_lsd3.0_csd0.60_asd0.2"

  # --- Antunes Geo Pooled (evo_unit) ---
  "--dataset antunes --model micro_cnn --features geo --split lopo --pooling multi --pool-by evo_unit --steps 400 --no-grounded --no-sat-head --coeff-prior-sd 1.0 --microcnn-channels 4 --microcnn-prior-sd 0.35 --microcnn-alpha-prior-sd 0.20 --microcnn-alpha-max 1.5 --overwrite --output-dir results/micro_cnn_lopo/antunes_geo_pooled_c4_lsd1.0_csd0.35_asd0.2"
  "--dataset antunes --model micro_cnn --features geo --split lopo --pooling multi --pool-by evo_unit --steps 400 --no-grounded --no-sat-head --coeff-prior-sd 1.0 --microcnn-channels 4 --microcnn-prior-sd 0.60 --microcnn-alpha-prior-sd 0.20 --microcnn-alpha-max 1.5 --overwrite --output-dir results/micro_cnn_lopo/antunes_geo_pooled_c4_lsd1.0_csd0.60_asd0.2"
  "--dataset antunes --model micro_cnn --features geo --split lopo --pooling multi --pool-by evo_unit --steps 400 --no-grounded --no-sat-head --coeff-prior-sd 1.0 --microcnn-channels 8 --microcnn-prior-sd 0.35 --microcnn-alpha-prior-sd 0.20 --microcnn-alpha-max 1.5 --overwrite --output-dir results/micro_cnn_lopo/antunes_geo_pooled_c8_lsd1.0_csd0.35_asd0.2"
  "--dataset antunes --model micro_cnn --features geo --split lopo --pooling multi --pool-by evo_unit --steps 400 --no-grounded --no-sat-head --coeff-prior-sd 1.0 --microcnn-channels 8 --microcnn-prior-sd 0.60 --microcnn-alpha-prior-sd 0.20 --microcnn-alpha-max 1.5 --overwrite --output-dir results/micro_cnn_lopo/antunes_geo_pooled_c8_lsd1.0_csd0.60_asd0.2"

  # --- Antunes AlphaEarth Pooled (evo_unit) ---
  "--dataset antunes --model micro_cnn --features alphaearth --split lopo --pooling multi --pool-by evo_unit --steps 400 --no-grounded --no-sat-head --coeff-prior-sd 0.5 --microcnn-channels 4 --microcnn-prior-sd 0.35 --microcnn-alpha-prior-sd 0.20 --microcnn-alpha-max 1.5 --overwrite --output-dir results/micro_cnn_lopo/antunes_ae_pooled_c4_lsd0.5_csd0.35_asd0.2"
  "--dataset antunes --model micro_cnn --features alphaearth --split lopo --pooling multi --pool-by evo_unit --steps 400 --no-grounded --no-sat-head --coeff-prior-sd 0.5 --microcnn-channels 4 --microcnn-prior-sd 0.60 --microcnn-alpha-prior-sd 0.20 --microcnn-alpha-max 1.5 --overwrite --output-dir results/micro_cnn_lopo/antunes_ae_pooled_c4_lsd0.5_csd0.60_asd0.2"
  "--dataset antunes --model micro_cnn --features alphaearth --split lopo --pooling multi --pool-by evo_unit --steps 400 --no-grounded --no-sat-head --coeff-prior-sd 0.5 --microcnn-channels 8 --microcnn-prior-sd 0.35 --microcnn-alpha-prior-sd 0.20 --microcnn-alpha-max 1.5 --overwrite --output-dir results/micro_cnn_lopo/antunes_ae_pooled_c8_lsd0.5_csd0.35_asd0.2"
  "--dataset antunes --model micro_cnn --features alphaearth --split lopo --pooling multi --pool-by evo_unit --steps 400 --no-grounded --no-sat-head --coeff-prior-sd 0.5 --microcnn-channels 8 --microcnn-prior-sd 0.60 --microcnn-alpha-prior-sd 0.20 --microcnn-alpha-max 1.5 --overwrite --output-dir results/micro_cnn_lopo/antunes_ae_pooled_c8_lsd0.5_csd0.60_asd0.2"
)

TASK_ID="${SLURM_ARRAY_TASK_ID}"
ARGS="${EXPERIMENTS[$TASK_ID]}"
echo "=== SLURM MicroCNN Task ${TASK_ID} su $(hostname) | Args: ${ARGS} ==="
"${PYTHON}" -u loop_wade.py ${ARGS}
