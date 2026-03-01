#!/bin/bash
# Submit with: sbatch training/slurm_diagnostic.sh

#SBATCH --job-name=activeraredx_diagnostic
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=2:00:00
#SBATCH --output=logs/diagnostic_%j.out
#SBATCH --error=logs/diagnostic_%j.err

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
echo "DIAGNOSTIC RUN — Stage 1 Health Check (20 epochs)"
echo "========================================================================"
echo "Job ID:        $SLURM_JOB_ID"
echo "Node:          $SLURMD_NODENAME"
echo "Start time:    $(date)"
echo "Working dir:   $(pwd)"
echo "Git commit:    $(git rev-parse HEAD 2>/dev/null || echo 'not a git repo')"
echo ""
echo "GPU Information:"
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader 2>/dev/null || echo "nvidia-smi not available"
echo ""
python -c "import torch; print(f'PyTorch: {torch.__version__}'); print(f'CUDA available: {torch.cuda.is_available()}'); print(f'CUDA device: {torch.cuda.get_device_name(0) if torch.cuda.is_available() else \"N/A\"}')" 2>/dev/null || echo "PyTorch check skipped"
echo "========================================================================"

mkdir -p logs checkpoints/diagnostic

export PYTHONUNBUFFERED=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

CMD="python training/train_diagnostic.py \
    --epochs 20 \
    --batch-size 256 \
    --lr 3e-4 \
    --latent-dim 32 \
    --encoder-hidden 128 \
    --decoder-hidden 256 \
    --disease-weight 2.0 \
    --beta 1.0 \
    --kl-annealing-epochs 25 \
    --free-bits 0.5 \
    --min-observed-phenotypes 3 \
    --gnn-embed-dim 64 \
    --device cuda \
    --seed 42 \
    --data-dir data/ \
    --output-dir checkpoints/diagnostic/ \
    --phenotype-embeddings checkpoints/phenotype_embeddings.pt \
    --disease-embeddings checkpoints/disease_embeddings.pt \
    --diagnostic-mode"

echo ""
echo "COMMAND:"
echo "$CMD"
echo "========================================================================"
echo ""

eval $CMD
EXIT_CODE=$?

echo ""
echo "========================================================================"
echo "FINISHED"
echo "========================================================================"
echo "Exit code:  $EXIT_CODE"
echo "End time:   $(date)"

if [ $EXIT_CODE -eq 2 ]; then
    echo "NaN/Inf detected — intentional early stop. See verdict.json for details."
elif [ $EXIT_CODE -ne 0 ]; then
    echo "TRAINING SCRIPT CRASHED — CHECK ERR LOG"
fi

echo "========================================================================"

exit $EXIT_CODE
