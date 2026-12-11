#!/bin/bash

# ------------------------------------------------------------
#  sbatch submit_slurm_scores.sh
# ------------------------------------------------------------

#SBATCH --job-name=lowptfwdscore
#SBATCH -p GPU                     # GPU partition
#SBATCH -N1                        # single node
#SBATCH -n8                        # 8 CPU cores
#SBATCH --gres=gpu:1               # request 1 GPU
#SBATCH --mem=50G                  # 50 GB RAM

# Email notification (optional)
#SBATCH --mail-user=your.email@example.com
#SBATCH --mail-type=ALL

# Log files
#SBATCH --output=/path/to/lundnet/qg_analysis_data/jet2m_ParT/logs/slurm-scoring-%j.out

# Submit by: sbatch submit_slurm_score.sh

# ------------------------------------------------------------
#  Environment setup
# ------------------------------------------------------------

echo "===> Current directory before cd:"
pwd

# Move into SRJ project folder
cd /path/to/lundnet
echo "===> Switched directory to:"
pwd

echo "===> Hostname:"
hostname

echo "===> Activating conda environment..."
source /share/data1/xucaphue/setup.sh
conda activate /share/data1/xucaphue/envs/pytorch_py39_cu126
echo "Activated env: $CONDA_DEFAULT_ENV"

echo "CUDA_VISIBLE_DEVICES: $CUDA_VISIBLE_DEVICES"

# ------------------------------------------------------------
#  Run scoring (supports multi-model evaluation)
# ------------------------------------------------------------

CONFIG_FILE="configs/config_make_scores_SRJ.yaml"

echo ""
echo "===> Starting SRJ scoring..."
echo "Using config: $CONFIG_FILE"

python test_make_scores_SRJ.py "$CONFIG_FILE"

echo "===> Job finished."