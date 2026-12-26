#!/usr/bin/env bash
#SBATCH --job-name=ilg-mcnn2
#SBATCH --partition=gpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=48G
#SBATCH --gres=gpu:1
#SBATCH --time=08:00:00
#SBATCH --array=0-11
#SBATCH --output=/scratch/izar/adelfio/ilg-toolkit/results/logs/slurm_microcnn2_%A_%a.out
#SBATCH --error=/scratch/izar/adelfio/ilg-toolkit/results/logs/slurm_microcnn2_%A_%a.err

set -euo pipefail

cd /scratch/izar/adelfio/ilg-toolkit
mkdir -p results/logs results/micro_cnn_lopo
export XLA_PYTHON_CLIENT_PREALLOCATE=false
export MPLCONFIGDIR="/tmp/mpl_cache_${SLURM_JOB_ID:-0}_${SLURM_ARRAY_TASK_ID:-0}"
PYTHON="/scratch/izar/adelfio/ilg-toolkit/.venv/bin/python"

# 12 esperimenti mirati LOPO Pooled:
#   0..3  : Ablazione A (C=0: Pixel-Linear 30m + Holder Pooling alpha, zero parametri CNN non-convessi!)
#   4..11 : Ablazione B (C=4: MicroCNN stabilizzata con seed fisso tra fold, dsd=0.08 su W_bot/K_dw, e csd stretto in {0.06, 0.12})
EXPERIMENTS=(
  # --- Ablazione A: C=0 (Pixel-Linear 30m + Holder Pooling alpha) ---
  "--dataset wade --model micro_cnn --features geo --split lopo --pooling multi --pool-by evo_unit --steps 800 --no-grounded --no-sat-head --coeff-prior-sd 7.0 --microcnn-channels 0 --microcnn-prior-sd 0.10 --microcnn-dir-prior-sd 0.08 --microcnn-alpha-prior-sd 0.20 --microcnn-alpha-max 1.5 --overwrite --output-dir results/micro_cnn_lopo/wade_geo_pooled_c0_holder_lsd7.0_asd0.2"
  "--dataset wade --model micro_cnn --features alphaearth --split lopo --pooling multi --pool-by evo_unit --steps 800 --no-grounded --no-sat-head --coeff-prior-sd 3.0 --microcnn-channels 0 --microcnn-prior-sd 0.10 --microcnn-dir-prior-sd 0.08 --microcnn-alpha-prior-sd 0.20 --microcnn-alpha-max 1.5 --overwrite --output-dir results/micro_cnn_lopo/wade_ae_pooled_c0_holder_lsd3.0_asd0.2"
  "--dataset antunes --model micro_cnn --features geo --split lopo --pooling multi --pool-by evo_unit --steps 400 --no-grounded --no-sat-head --coeff-prior-sd 1.0 --microcnn-channels 0 --microcnn-prior-sd 0.10 --microcnn-dir-prior-sd 0.08 --microcnn-alpha-prior-sd 0.20 --microcnn-alpha-max 1.5 --overwrite --output-dir results/micro_cnn_lopo/antunes_geo_pooled_c0_holder_lsd1.0_asd0.2"
  "--dataset antunes --model micro_cnn --features alphaearth --split lopo --pooling multi --pool-by evo_unit --steps 400 --no-grounded --no-sat-head --coeff-prior-sd 0.5 --microcnn-channels 0 --microcnn-prior-sd 0.10 --microcnn-dir-prior-sd 0.08 --microcnn-alpha-prior-sd 0.20 --microcnn-alpha-max 1.5 --overwrite --output-dir results/micro_cnn_lopo/antunes_ae_pooled_c0_holder_lsd0.5_asd0.2"

  # --- Ablazione B: C=4 Stabilizzata (seed fisso + dsd=0.08 + csd in {0.06, 0.12}) ---
  "--dataset wade --model micro_cnn --features geo --split lopo --pooling multi --pool-by evo_unit --steps 800 --no-grounded --no-sat-head --coeff-prior-sd 7.0 --microcnn-channels 4 --microcnn-prior-sd 0.06 --microcnn-dir-prior-sd 0.08 --microcnn-alpha-prior-sd 0.20 --microcnn-alpha-max 1.5 --overwrite --output-dir results/micro_cnn_lopo/wade_geo_pooled_c4_stab_lsd7.0_csd0.06_dsd0.08_asd0.2"
  "--dataset wade --model micro_cnn --features geo --split lopo --pooling multi --pool-by evo_unit --steps 800 --no-grounded --no-sat-head --coeff-prior-sd 7.0 --microcnn-channels 4 --microcnn-prior-sd 0.12 --microcnn-dir-prior-sd 0.08 --microcnn-alpha-prior-sd 0.20 --microcnn-alpha-max 1.5 --overwrite --output-dir results/micro_cnn_lopo/wade_geo_pooled_c4_stab_lsd7.0_csd0.12_dsd0.08_asd0.2"
  "--dataset wade --model micro_cnn --features alphaearth --split lopo --pooling multi --pool-by evo_unit --steps 800 --no-grounded --no-sat-head --coeff-prior-sd 3.0 --microcnn-channels 4 --microcnn-prior-sd 0.06 --microcnn-dir-prior-sd 0.08 --microcnn-alpha-prior-sd 0.20 --microcnn-alpha-max 1.5 --overwrite --output-dir results/micro_cnn_lopo/wade_ae_pooled_c4_stab_lsd3.0_csd0.06_dsd0.08_asd0.2"
  "--dataset wade --model micro_cnn --features alphaearth --split lopo --pooling multi --pool-by evo_unit --steps 800 --no-grounded --no-sat-head --coeff-prior-sd 3.0 --microcnn-channels 4 --microcnn-prior-sd 0.12 --microcnn-dir-prior-sd 0.08 --microcnn-alpha-prior-sd 0.20 --microcnn-alpha-max 1.5 --overwrite --output-dir results/micro_cnn_lopo/wade_ae_pooled_c4_stab_lsd3.0_csd0.12_dsd0.08_asd0.2"
  "--dataset antunes --model micro_cnn --features geo --split lopo --pooling multi --pool-by evo_unit --steps 400 --no-grounded --no-sat-head --coeff-prior-sd 1.0 --microcnn-channels 4 --microcnn-prior-sd 0.06 --microcnn-dir-prior-sd 0.08 --microcnn-alpha-prior-sd 0.20 --microcnn-alpha-max 1.5 --overwrite --output-dir results/micro_cnn_lopo/antunes_geo_pooled_c4_stab_lsd1.0_csd0.06_dsd0.08_asd0.2"
  "--dataset antunes --model micro_cnn --features geo --split lopo --pooling multi --pool-by evo_unit --steps 400 --no-grounded --no-sat-head --coeff-prior-sd 1.0 --microcnn-channels 4 --microcnn-prior-sd 0.12 --microcnn-dir-prior-sd 0.08 --microcnn-alpha-prior-sd 0.20 --microcnn-alpha-max 1.5 --overwrite --output-dir results/micro_cnn_lopo/antunes_geo_pooled_c4_stab_lsd1.0_csd0.12_dsd0.08_asd0.2"
  "--dataset antunes --model micro_cnn --features alphaearth --split lopo --pooling multi --pool-by evo_unit --steps 400 --no-grounded --no-sat-head --coeff-prior-sd 0.5 --microcnn-channels 4 --microcnn-prior-sd 0.06 --microcnn-dir-prior-sd 0.08 --microcnn-alpha-prior-sd 0.20 --microcnn-alpha-max 1.5 --overwrite --output-dir results/micro_cnn_lopo/antunes_ae_pooled_c4_stab_lsd0.5_csd0.06_dsd0.08_asd0.2"
  "--dataset antunes --model micro_cnn --features alphaearth --split lopo --pooling multi --pool-by evo_unit --steps 400 --no-grounded --no-sat-head --coeff-prior-sd 0.5 --microcnn-channels 4 --microcnn-prior-sd 0.12 --microcnn-dir-prior-sd 0.08 --microcnn-alpha-prior-sd 0.20 --microcnn-alpha-max 1.5 --overwrite --output-dir results/micro_cnn_lopo/antunes_ae_pooled_c4_stab_lsd0.5_csd0.12_dsd0.08_asd0.2"
)

TASK_ID="${SLURM_ARRAY_TASK_ID}"
ARGS="${EXPERIMENTS[$TASK_ID]}"
echo "=== SLURM MicroCNN v2 Task ${TASK_ID} su $(hostname) | Args: ${ARGS} ==="
"${PYTHON}" -u loop_wade.py ${ARGS}
