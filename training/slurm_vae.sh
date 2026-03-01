#!/bin/bash
# Phase 3: Full VAE training with early stopping
# Submit with: sbatch training/slurm_vae.sh
# Requires: Phase 1 (GNN) outputs in checkpoints/

#SBATCH --job-name=ardx-vae
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=4:00:00
#SBATCH --output=logs/vae_%j.out
#SBATCH --error=logs/vae_%j.err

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
echo "PHASE 3: Full VAE Training"
echo "========================================================================"
echo "Job ID:        $SLURM_JOB_ID"
echo "Node:          $SLURMD_NODENAME"
echo "Start time:    $(date)"
echo ""
echo "GPU Information:"
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader 2>/dev/null || echo "nvidia-smi not available"
echo ""
python -c "import torch; print(f'CUDA device: {torch.cuda.get_device_name(0) if torch.cuda.is_available() else \"N/A\"}')" 2>/dev/null
python -c "import wandb; print(f'wandb: {wandb.__version__}')" 2>/dev/null || echo "wandb not available"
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
    --phase vae \
    --data-dir data/ \
    --output-dir checkpoints/ \
    --vae-epochs 100 \
    --vae-lr 3e-4 \
    --batch-size 256 \
    --device cuda \
    --wandb \
    --wandb-project activeraredx \
    --wandb-name "vae-${SLURM_JOB_ID}"

EXIT_CODE=$?
echo ""
echo "========================================================================"
echo "FINISHED — Phase 3 (Full VAE)"
echo "========================================================================"
echo "Exit code:  $EXIT_CODE"
echo "End time:   $(date)"
echo ""
echo "Output:"
ls -lh checkpoints/vae_best.pt 2>/dev/null || echo "  vae_best.pt not found"
echo "========================================================================"

exit $EXIT_CODE
