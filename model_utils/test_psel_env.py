python - << EOF
import torch
from pointnet2_ops import pointnet2_utils

print(torch.__version__)
print(torch.cuda.is_available())
print("PointNet2 OK")
EOF