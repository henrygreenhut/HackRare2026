#!/bin/bash
# Submit with: sbatch training/slurm_train.sh

#SBATCH --job-name=activeraredx-train
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=8:00:00
#SBATCH --output=logs/train_%j.out
#SBATCH --error=logs/train_%j.err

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
echo "JOB INFO"
echo "========================================================================"
echo "Job ID:        $SLURM_JOB_ID"
echo "Node:          $SLURMD_NODENAME"
echo "Start time:    $(date)"
echo "Working dir:   $(pwd)"
echo ""
echo "GPU Information:"
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader 2>/dev/null || echo "nvidia-smi not available"
echo ""
python -c "import torch; print(f'PyTorch: {torch.__version__}'); print(f'CUDA available: {torch.cuda.is_available()}'); print(f'CUDA device: {torch.cuda.get_device_name(0) if torch.cuda.is_available() else \"N/A\"}')" 2>/dev/null || echo "PyTorch check skipped"
echo ""
python -c "import wandb; print(f'wandb: {wandb.__version__}')" 2>/dev/null || echo "wandb not available"
echo "========================================================================"

mkdir -p logs checkpoints

# Unbuffered output so logs appear in real time
export PYTHONUNBUFFERED=1
# Reduce CUDA memory fragmentation
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

python training/train_all.py \
    --data-dir data/ \
    --output-dir checkpoints/ \
    --gnn-epochs 50 \
    --vae-epochs 100 \
    --batch-size 256 \
    --gnn-lr 1e-4 \
    --vae-lr 3e-4 \
    --device cuda \
    --wandb \
    --wandb-project activeraredx \
    --wandb-name "train-${SLURM_JOB_ID}"

EXIT_CODE=$?
echo ""
echo "========================================================================"
echo "FINISHED"
echo "========================================================================"
echo "Exit code:  $EXIT_CODE"
echo "End time:   $(date)"
echo "========================================================================"

exit $EXIT_CODE
