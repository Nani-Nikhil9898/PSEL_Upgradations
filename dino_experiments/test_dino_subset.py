import sys
import torch

sys.path.append("..")

from data_utils import ModelNet40_Reg

dataset = ModelNet40_Reg(
    num_subsampled_rate=0.5,
    partition='train',
    noise=False,
    partial_source=True,
    unseen=False
)

sample = dataset[0]

idx1 = sample[6]

full_dino = torch.load(
    "multiview_point_features.pt"
)

print("Full:", full_dino.shape)

tgt_dino = full_dino[idx1]

print("Target:", tgt_dino.shape)