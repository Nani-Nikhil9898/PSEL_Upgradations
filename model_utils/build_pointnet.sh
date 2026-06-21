#!/bin/bash
#SBATCH --job-name=build_pointnet
#SBATCH --partition=gpupart
#SBATCH --gres=gpu:1
#SBATCH --mem=16G
#SBATCH --output=build_pointnet_%j.out
#SBATCH --error=build_pointnet_%j.err

source ~/miniconda3/etc/profile.d/conda.sh
conda activate psel_dino

export PYTHONPATH=$HOME/mtech_project/PPL/Pointnet2_PyTorch/pointnet2_ops_lib:$PYTHONPATH

echo "===== GPU ====="
nvidia-smi

echo "===== PYTHON ====="
which python

python - << EOF
import torch
print(torch.__file__)
print(torch.__version__)
print(torch.cuda.is_available())
EOF

cd ~/mtech_project/PPL/Pointnet2_PyTorch/pointnet2_ops_lib

pip install -e .

python - << EOF
import pointnet2_ops._ext
print("POINTNET2 SUCCESS")
EOF