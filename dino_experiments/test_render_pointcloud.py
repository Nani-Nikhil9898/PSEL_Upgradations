import os
import sys
import numpy as np
import matplotlib.pyplot as plt

sys.path.append("..")

from data_utils import ModelNet40_Reg

dataset = ModelNet40_Reg(
    num_subsampled_rate=0.5,
    partition='train',
    noise=False,
    partial_source=False,
    unseen=False
)

sample = dataset[0]

src = sample[0]

if hasattr(src, "numpy"):
    src = src.numpy()

if src.shape[0] == 3:
    src = src.T

print("Point cloud shape:", src.shape)

os.makedirs("renders", exist_ok=True)

for i in range(8):

    angle = (2*np.pi*i)/8

    R = np.array([
        [np.cos(angle), 0, np.sin(angle)],
        [0, 1, 0],
        [-np.sin(angle), 0, np.cos(angle)]
    ])

    pts = src @ R.T

    plt.figure(figsize=(4,4))

    plt.scatter(
        pts[:,0],
        pts[:,1],
        s=2
    )

    plt.axis("off")

    plt.savefig(
        f"renders/view_{i}.png",
        bbox_inches="tight",
        pad_inches=0
    )

    plt.close()

print("Finished.")