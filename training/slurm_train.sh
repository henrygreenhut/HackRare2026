#!/bin/bash
# Submit with: sbatch training/slurm_train.sh

#SBATCH --job-name=activeraredx-train
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=6:00:00
#SBATCH --output=logs/train_%j.out
#SBATCH --error=logs/train_%j.err

module load python/3.11.11-5e66
module load cuda/12.9.0-cinr 2>/dev/null || echo "Note: cuda module not loaded, continuing anyway"
VENV_PATH="$(pwd)/venv/bin/activate"
if [ -f "$VENV_PATH" ]; then
    source "$VENV_PATH"
    echo "Virtual environment activated"
else
    echo "Warning: Virtual environment not found at $VENV_PATH"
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
python -c "import torch; print(f'PyTorch: {torch.__version__}'); print(f'CUDA available: {torch.cuda.is_available()}')" 2>/dev/null || echo "PyTorch check skipped"
echo "========================================================================"

mkdir -p logs checkpoints

python training/train_all.py \
    --data-dir data/ \
    --output-dir checkpoints/ \
    --gnn-epochs 50 \
    --vae-epochs 100 \
    --batch-size 256 \
    --gnn-lr 1e-4 \
    --vae-lr 3e-4 \
    --device cuda
