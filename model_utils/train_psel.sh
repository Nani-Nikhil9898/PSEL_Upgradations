#!/bin/bash
#SBATCH --job-name=PSEL_1epoch
#SBATCH --partition=gpupart
#SBATCH --gres=gpu:1
#SBATCH --mem=32G
#SBATCH --output=PSEL_%j.out
#SBATCH --error=PSEL_%j.err

source ~/miniconda3/etc/profile.d/conda.sh
conda activate psel_clean

export CUDA_HOME=$HOME/miniconda3/envs/pointnet_build
export LD_LIBRARY_PATH=$CUDA_HOME/lib:$CUDA_HOME/lib64:$LD_LIBRARY_PATH

export PYTHONPATH=$HOME/mtech_project/PPL/Pointnet2_PyTorch/pointnet2_ops_lib:$PYTHONPATH

cd ~/mtech_project/PPL/PSEL/model_utils

echo "===== PYTHON ====="
which python

echo "===== PIP ====="
which pip

python -c "
import os
print('cwd=', os.getcwd())
"

ls -la

python main.py