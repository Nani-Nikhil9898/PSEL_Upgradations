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

src = sample[0]
tgt = sample[1]

idx1 = sample[6]
perm = sample[7]

print("src:", src.shape)
print("tgt:", tgt.shape)

print("idx1:", idx1.shape)
print("perm:", perm.shape)

full_dino = torch.load(
    "../dino_bank/train/0.pt"
)

print(
    "full_dino:",
    full_dino.shape
)

src_dino = full_dino[perm]

print(
    "src_dino:",
    src_dino.shape
)

tgt_dino = src_dino[idx1]

print(
    "tgt_dino:",
    tgt_dino.shape
)

print(
    "dtype:",
    tgt_dino.dtype
)