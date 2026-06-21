#!/bin/bash
#SBATCH --job-name=PSEL_10epoch
#SBATCH --partition=gpupart_p100
#SBATCH --gres=gpu:1
#SBATCH --mem=16G
#SBATCH --output=PSEL_baseline_%j.out
#SBATCH --error=PSEL_baseline_%j.err

source ~/miniconda3/etc/profile.d/conda.sh
conda activate psel_dino

export PYTHONNOUSERSITE=1

export CUDA_HOME=$HOME/miniconda3/envs/pointnet_build
export PATH=$PATH:$CUDA_HOME/bin
export LD_LIBRARY_PATH=$CUDA_HOME/lib:$CUDA_HOME/lib64:$LD_LIBRARY_PATH

export PYTHONPATH=$HOME/mtech_project/PPL/Pointnet2_PyTorch/pointnet2_ops_lib:$PYTHONPATH

echo "===== ENV CHECK ====="
which python
which pip
which nvcc

cd ~/mtech_project/PPL/PSEL/model_utils

echo "===== CONDA ====="
which python

python - << EOF
import torch
print("torch:", torch.__version__)
print("cuda:", torch.version.cuda)
print("gpu available:", torch.cuda.is_available())
EOF

echo "===== PROTOBUF ====="

python - << EOF
import sys
print("exe:", sys.executable)

try:
    from google.protobuf.json_format import MessageToJson
    print("PROTOBUF OK")
except Exception as e:
    print("PROTOBUF FAIL:", e)
EOF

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

echo "===== POINTNET TEST ====="

python - << EOF
import pointnet2_ops._ext
print("POINTNET2 SUCCESS")
EOF

# time python main.py --use_dino --reflection
time python main.py