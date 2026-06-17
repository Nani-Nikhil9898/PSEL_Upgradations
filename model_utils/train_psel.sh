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

# ls -la

echo "===== HDF5 LOCK SET =====" 

export HDF5_USE_FILE_LOCKING=FALSE
echo "HDF5_USE_FILE_LOCKING=$HDF5_USE_FILE_LOCKING"

echo "===== HDF5 TEST ====="

python - << EOF
import h5py

fname="/home/mtech1/25CS60R51/mtech_project/sem2/OverlapPredator/data/modelnet40_ply_hdf5_2048/ply_data_train2.h5"

f=h5py.File(fname,"r")

print("data:", f["data"].shape)
print("label:", f["label"].shape)

x=f["data"][:]
y=f["label"][:]

print("SUCCESS:", x.shape, y.shape)

f.close()
EOF

echo "===== MEMORY ====="
free -h

python main.py