#!/bin/bash
# Phase 2: VAE diagnostic (short sanity-check run)
# Submit with: sbatch training/slurm_vae_diagnostic.sh
# Requires: Phase 1 (GNN) outputs in checkpoints/

#SBATCH --job-name=ardx-vae-diag
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=0:30:00
#SBATCH --output=logs/vae_diag_%j.out
#SBATCH --error=logs/vae_diag_%j.err

set -euo pipefail

module load python/3.11.11-5e66
module load cuda/12.9.0-cinr 2>/dev/null || true

VENV_PATH="$(pwd)/venv/bin/activate"
if [ -f "$VENV_PATH" ]; then
    source "$VENV_PATH"
    echo "Virtual environment activated"
else
    echo "FATAL: Virtual environment not found at $VENV_PATH" >&2
    exit 1
fi

echo "========================================================================"
echo "PHASE 2: VAE Diagnostic (5-epoch sanity check)"
echo "========================================================================"
echo "Job ID:        $SLURM_JOB_ID"
echo "Node:          $SLURMD_NODENAME"
echo "Start time:    $(date)"
echo ""
python -c "import torch; print(f'CUDA device: {torch.cuda.get_device_name(0) if torch.cuda.is_available() else \"N/A\"}')" 2>/dev/null
echo "========================================================================"

mkdir -p logs checkpoints

# Verify GNN outputs exist
for f in checkpoints/phenotype_embeddings.pt checkpoints/kg_metadata.pt; do
    if [ ! -f "$f" ]; then
        echo "FATAL: $f not found. Run slurm_gnn.sh first." >&2
        exit 1
    fi
done

export PYTHONUNBUFFERED=1

python training/train_all.py \
    --phase vae-diagnostic \
    --data-dir data/ \
    --output-dir checkpoints/ \
    --vae-epochs 5 \
    --vae-lr 3e-4 \
    --batch-size 256 \
    --device cuda \
    --wandb \
    --wandb-project activeraredx \
    --wandb-name "vae-diag-${SLURM_JOB_ID}"

EXIT_CODE=$?
echo ""
echo "========================================================================"
echo "FINISHED — Phase 2 (VAE Diagnostic)"
echo "========================================================================"
echo "Exit code:  $EXIT_CODE"
echo "End time:   $(date)"
echo "========================================================================"

exit $EXIT_CODE
