#!/bin/bash
# Phase 1 (FALLBACK): Extract embeddings from SHEPHERD pretrained weights
# No GNN training — single forward pass only. Completes in minutes.
# Submit with: sbatch training/slurm_gnn_frozen.sh
# Produces the same artifacts as slurm_gnn.sh (minus gnn_finetuned.pt)

#SBATCH --job-name=ardx-gnn-frozen
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=48G
#SBATCH --time=0:30:00
#SBATCH --output=logs/gnn_frozen_%j.out
#SBATCH --error=logs/gnn_frozen_%j.err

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
echo "PHASE 1 (FROZEN): SHEPHERD Embedding Extraction"
echo "========================================================================"
echo "Job ID:        $SLURM_JOB_ID"
echo "Node:          $SLURMD_NODENAME"
echo "Start time:    $(date)"
echo ""
echo "GPU Information:"
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader 2>/dev/null || echo "nvidia-smi not available"
echo ""
python -c "import torch; print(f'PyTorch: {torch.__version__}'); print(f'CUDA available: {torch.cuda.is_available()}'); print(f'CUDA device: {torch.cuda.get_device_name(0) if torch.cuda.is_available() else \"N/A\"}')" 2>/dev/null || echo "PyTorch check skipped"
python -c "import wandb; print(f'wandb: {wandb.__version__}')" 2>/dev/null || echo "wandb not available"
echo "========================================================================"

# Verify SHEPHERD checkpoint exists
if [ ! -f "data/shepherd/pretrain.ckpt" ]; then
    echo "FATAL: data/shepherd/pretrain.ckpt not found" >&2
    exit 1
fi

mkdir -p logs checkpoints

export PYTHONUNBUFFERED=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

python training/train_all.py \
    --phase gnn-frozen \
    --data-dir data/ \
    --output-dir checkpoints/ \
    --device cuda \
    --wandb \
    --wandb-project activeraredx \
    --wandb-name "gnn-frozen-${SLURM_JOB_ID}"

EXIT_CODE=$?
echo ""
echo "========================================================================"
echo "FINISHED — Phase 1 (GNN Frozen)"
echo "========================================================================"
echo "Exit code:  $EXIT_CODE"
echo "End time:   $(date)"
echo ""
echo "Outputs:"
ls -lh checkpoints/phenotype_embeddings.pt checkpoints/disease_embeddings.pt \
      checkpoints/kg_metadata.pt checkpoints/gnn_eval.json 2>/dev/null || echo "  (some outputs missing)"
echo "========================================================================"

exit $EXIT_CODE
