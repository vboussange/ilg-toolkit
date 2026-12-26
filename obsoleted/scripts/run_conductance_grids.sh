#!/usr/bin/env bash
#SBATCH --job-name=ilg-cgrids
#SBATCH --partition=gpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=48G
#SBATCH --gres=gpu:1
#SBATCH --time=04:00:00
#SBATCH --array=0-10
#SBATCH --output=/scratch/izar/adelfio/ilg-toolkit/results/logs/slurm_cgrids_%A_%a.out
#SBATCH --error=/scratch/izar/adelfio/ilg-toolkit/results/logs/slurm_cgrids_%A_%a.err

set -euo pipefail

cd /scratch/izar/adelfio/ilg-toolkit
mkdir -p results/logs results/conductance_grids_runs
export UV_LINK_MODE=copy
export XLA_PYTHON_CLIENT_PREALLOCATE=false

# Rilancio degli 11 modelli selezionati con salvataggio delle griglie di conduttanza 2D
# (`conductance_grids/<region>.npz`) e metriche di stabilita inter-fold (`conductance_grid_stability.csv`):
#   0..3  : Wade LOPO Log-Linear (geo single s3.0, geo pooled s7.0, AE pooled s3.0, AE pooled s7.0)
#   4..6  : Antunes LOPO Log-Linear (geo single s1.5, geo pooled evo_unit s1.0, AE pooled evo_unit s0.5)
#   7..8  : Antunes 5-fold ResNet9 ms3 (geo (0.04,0.008), AE (0.02,0.004))
#   9..10 : Wade 5-fold ResNet9 pooled species (geo (0.08,0.015), AE (0.02,0.004))
EXPERIMENTS=(
  "--dataset wade    --model loglinear --features geo        --split lopo  --pooling single --no-grounded --no-sat-head --coeff-prior-sd 3.0 --overwrite --output-dir results/conductance_grids_runs/wade_ll_geo_single_sd3.0"
  "--dataset wade    --model loglinear --features geo        --split lopo  --pooling multi --pool-by evo_unit --steps 800 --no-grounded --no-sat-head --coeff-prior-sd 7.0 --overwrite --output-dir results/conductance_grids_runs/wade_ll_geo_pooled_sd7.0"
  "--dataset wade    --model loglinear --features alphaearth --split lopo  --pooling multi --pool-by evo_unit --steps 400 --no-grounded --no-sat-head --coeff-prior-sd 3.0 --overwrite --output-dir results/conductance_grids_runs/wade_ll_ae_pooled_sd3.0"
  "--dataset wade    --model loglinear --features alphaearth --split lopo  --pooling multi --pool-by evo_unit --steps 800 --no-grounded --no-sat-head --coeff-prior-sd 7.0 --overwrite --output-dir results/conductance_grids_runs/wade_ll_ae_pooled_sd7.0"
  "--dataset antunes --model loglinear --features geo        --split lopo  --pooling single --no-grounded --no-sat-head --coeff-prior-sd 1.5 --overwrite --output-dir results/conductance_grids_runs/antunes_ll_geo_single_sd1.5"
  "--dataset antunes --model loglinear --features geo        --split lopo  --pooling multi --pool-by evo_unit --steps 400 --no-grounded --no-sat-head --coeff-prior-sd 1.0 --overwrite --output-dir results/conductance_grids_runs/antunes_ll_geo_pooled_sd1.0"
  "--dataset antunes --model loglinear --features alphaearth --split lopo  --pooling multi --pool-by evo_unit --steps 400 --no-grounded --no-sat-head --coeff-prior-sd 0.5 --overwrite --output-dir results/conductance_grids_runs/antunes_ll_ae_pooled_sd0.5"
  "--dataset antunes --model resnet    --features geo        --split 5fold --pooling multi --pool-by evo_unit --multispecies --steps 300 --eval-every 15 --patch-microbatch-size 256 --no-grounded --no-sat-head --resnet-channels 16 32 64 --resnet-prior-sd 0.04 --resnet-head-prior-sd 0.008 --overwrite --output-dir results/conductance_grids_runs/antunes_resnet_geo_ms3_rsd0.04_hsd0.008"
  "--dataset antunes --model resnet    --features alphaearth --split 5fold --pooling multi --pool-by evo_unit --multispecies --steps 300 --eval-every 15 --patch-microbatch-size 256 --no-grounded --no-sat-head --resnet-channels 16 32 64 --resnet-prior-sd 0.02 --resnet-head-prior-sd 0.004 --overwrite --output-dir results/conductance_grids_runs/antunes_resnet_ae_ms3_rsd0.02_hsd0.004"
  "--dataset wade    --model resnet    --features geo        --split 5fold --pooling multi --pool-by species  --steps 300 --eval-every 15 --patch-microbatch-size 256 --no-grounded --no-sat-head --resnet-channels 16 32 64 --resnet-prior-sd 0.08 --resnet-head-prior-sd 0.015 --overwrite --output-dir results/conductance_grids_runs/wade_resnet_geo_rsd0.08_hsd0.015"
  "--dataset wade    --model resnet    --features alphaearth --split 5fold --pooling multi --pool-by species  --steps 300 --eval-every 15 --patch-microbatch-size 256 --no-grounded --no-sat-head --resnet-channels 16 32 64 --resnet-prior-sd 0.02 --resnet-head-prior-sd 0.004 --overwrite --output-dir results/conductance_grids_runs/wade_resnet_ae_rsd0.02_hsd0.004"
)

if [[ -z "${SLURM_ARRAY_TASK_ID:-}" ]]; then
  if command -v sbatch >/dev/null 2>&1 && [[ -z "${SLURM_JOB_ID:-}" ]]; then
    echo "Sottometto gli 11 job con salvataggio griglie di conduttanza a SLURM..."
    sbatch "$0"
    echo "Controlla lo stato con: squeue -u $USER"
    exit 0
  else
    for idx in "${!EXPERIMENTS[@]}"; do
      echo "=== Avvio esperimento [$idx]: ${EXPERIMENTS[$idx]} ==="
      .venv/bin/python -u loop_wade.py ${EXPERIMENTS[$idx]}
    done
    exit 0
  fi
fi

TASK_ID="${SLURM_ARRAY_TASK_ID}"
ARGS="${EXPERIMENTS[$TASK_ID]}"
echo "=== SLURM cgrids Task ${TASK_ID} su $(hostname) | Args: ${ARGS} ==="
.venv/bin/python -u loop_wade.py ${ARGS}
