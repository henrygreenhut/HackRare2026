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

module load python/3.11
module load cuda/12.1
source venv/bin/activate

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
