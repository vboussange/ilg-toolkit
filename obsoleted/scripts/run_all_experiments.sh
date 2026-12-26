#!/usr/bin/env bash
#SBATCH --job-name=ilg-lopo
#SBATCH --partition=gpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --gres=gpu:1
#SBATCH --time=06:00:00
#SBATCH --array=2-5
#SBATCH --output=/scratch/izar/adelfio/ilg-toolkit/results/logs/slurm_%A_%a.out
#SBATCH --error=/scratch/izar/adelfio/ilg-toolkit/results/logs/slurm_%A_%a.err

set -euo pipefail

cd /scratch/izar/adelfio/ilg-toolkit
mkdir -p results/logs
export UV_LINK_MODE=copy
export XLA_PYTHON_CLIENT_PREALLOCATE=false

# I 6 esperimenti rimanenti:
#   0: Wade    | Log-Linear | grounded (L + gamma * I)
#   1: Antunes | Log-Linear | grounded (L + gamma * I)
#   2: Wade    | ResNet9    | standard (no-grounded)
#   3: Wade    | ResNet9    | grounded (L + gamma * I)
#   4: Antunes | ResNet9    | standard (no-grounded)
#   5: Antunes | ResNet9    | grounded (L + gamma * I)
EXPERIMENTS=(
  "--dataset wade    --model loglinear --grounded"
  "--dataset antunes --model loglinear --grounded"
  "--dataset wade    --model resnet    --no-grounded --steps 300 --patch-microbatch-size 64"
  "--dataset wade    --model resnet    --grounded    --steps 300 --patch-microbatch-size 64"
  "--dataset antunes --model resnet    --no-grounded --steps 300 --patch-microbatch-size 64"
  "--dataset antunes --model resnet    --grounded    --steps 300 --patch-microbatch-size 64"
)

# Se lo script viene lanciato direttamente con `bash run_all_experiments.sh` dal nodo di login
# (fuori da SLURM), sottomette automaticamente il job array a SLURM (1 GPU per esperimento in parallelo).
if [[ -z "${SLURM_ARRAY_TASK_ID:-}" ]]; then
  if command -v sbatch >/dev/null 2>&1 && [[ -z "${SLURM_JOB_ID:-}" ]]; then
    echo "Sottometto i 6 esperimenti in parallelo a SLURM (1 GPU per task, array 0-5)..."
    sbatch "$0"
    echo "Controlla lo stato con: squeue -u $USER"
    echo "I log in tempo reale sono in: results/logs/"
    exit 0
  else
    # Siamo già dentro una sessione GPU interattiva (srun): aggiorna i plot esistenti ed esegue
    echo "Sessione GPU interattiva rilevata: aggiorno prima i grafici dei run completati..."
    uv run --no-sync python loop_wade.py --dataset wade --model loglinear --no-grounded --plot-only || true
    uv run --no-sync python loop_wade.py --dataset antunes --model loglinear --no-grounded --plot-only || true
    for idx in "${!EXPERIMENTS[@]}"; do
      echo "=== Avvio esperimento [$idx]: ${EXPERIMENTS[$idx]} ==="
      uv run --no-sync python loop_wade.py ${EXPERIMENTS[$idx]}
    done
    exit 0
  fi
fi

# Esecuzione del singolo task del Job Array SLURM sulla propria GPU dedicata
TASK_ID="${SLURM_ARRAY_TASK_ID}"
ARGS="${EXPERIMENTS[$TASK_ID]}"

if [[ "$TASK_ID" == "0" ]]; then
  # Rigenera anche grafici e slide Beamer puliti per i due esperimenti già completati
  uv run --no-sync python loop_wade.py --dataset wade --model loglinear --no-grounded --plot-only || true
  uv run --no-sync python loop_wade.py --dataset antunes --model loglinear --no-grounded --plot-only || true
fi

echo "=== SLURM Task ${TASK_ID} su $(hostname) | Args: ${ARGS} ==="
uv run --no-sync python loop_wade.py ${ARGS}
