#!/bin/bash
# Phase 4: Evaluation — calibration audit + conformal calibration
# Submit with: sbatch training/slurm_evaluate.sh
# Requires: Phase 1 (GNN) + Phase 3 (VAE) outputs in checkpoints/

#SBATCH --job-name=ardx-eval
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=1:00:00
#SBATCH --output=logs/eval_%j.out
#SBATCH --error=logs/eval_%j.err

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
echo "PHASE 4: Evaluation — Calibration Audit + Conformal"
echo "========================================================================"
echo "Job ID:        $SLURM_JOB_ID"
echo "Node:          $SLURMD_NODENAME"
echo "Start time:    $(date)"
echo ""
python -c "import torch; print(f'CUDA device: {torch.cuda.get_device_name(0) if torch.cuda.is_available() else \"N/A\"}')" 2>/dev/null
python -c "import wandb; print(f'wandb: {wandb.__version__}')" 2>/dev/null || echo "wandb not available"
echo "========================================================================"

mkdir -p logs checkpoints

# Verify required checkpoints exist
for f in checkpoints/phenotype_embeddings.pt checkpoints/kg_metadata.pt checkpoints/vae_best.pt; do
    if [ ! -f "$f" ]; then
        echo "FATAL: $f not found. Run earlier phases first." >&2
        exit 1
    fi
done

export PYTHONUNBUFFERED=1

python training/train_all.py \
    --phase evaluate \
    --data-dir data/ \
    --output-dir checkpoints/ \
    --device cuda \
    --wandb \
    --wandb-project activeraredx \
    --wandb-name "eval-${SLURM_JOB_ID}"

EXIT_CODE=$?
echo ""
echo "========================================================================"
echo "FINISHED — Phase 4 (Evaluation)"
echo "========================================================================"
echo "Exit code:  $EXIT_CODE"
echo "End time:   $(date)"
echo ""
echo "Outputs:"
ls -lh checkpoints/calibration_audit.json checkpoints/conformal_params.pkl 2>/dev/null || echo "  (some outputs missing)"
echo "========================================================================"

exit $EXIT_CODE
