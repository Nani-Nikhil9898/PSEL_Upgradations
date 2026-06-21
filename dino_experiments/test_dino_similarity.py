import os
import sys
import torch
import numpy as np

from PIL import Image
from torchvision import transforms

sys.path.append("..")

from data_utils import ModelNet40_Reg

###################################################
# CONFIG
###################################################

NUM_OBJECTS = 5
NUM_VIEWS = 8

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

print("Device:", DEVICE)

###################################################
# LOAD DINO
###################################################

print("Loading DINOv2...")

dino = torch.hub.load(
    "facebookresearch/dinov2",
    "dinov2_vitb14"
)

dino.eval()
dino.to(DEVICE)

print("DINO loaded.")

###################################################
# TRANSFORM
###################################################

transform = transforms.Compose([
    transforms.Resize((224,224)),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485,0.456,0.406],
        std=[0.229,0.224,0.225]
    )
])

###################################################
# DATASET
###################################################

dataset = ModelNet40_Reg(
    num_subsampled_rate=0.5,
    partition='train',
    noise=False,
    partial_source=False,
    unseen=False
)

###################################################
# RENDER FUNCTION
###################################################

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt

def render_views(points, save_dir):

    os.makedirs(save_dir, exist_ok=True)

    for i in range(NUM_VIEWS):

        angle = (2*np.pi*i)/NUM_VIEWS

        R = np.array([
            [np.cos(angle),0,np.sin(angle)],
            [0,1,0],
            [-np.sin(angle),0,np.cos(angle)]
        ])

        pts = points @ R.T

        plt.figure(figsize=(4,4))

        plt.scatter(
            pts[:,0],
            pts[:,1],
            s=2
        )

        plt.axis("off")

        plt.savefig(
            os.path.join(
                save_dir,
                f"view_{i}.png"
            ),
            bbox_inches="tight",
            pad_inches=0
        )

        plt.close()

###################################################
# DINO DESCRIPTOR
###################################################

def get_global_descriptor(points, object_id):

    render_dir = f"tmp_object_{object_id}"

    render_views(points, render_dir)

    view_features = []

    for i in range(NUM_VIEWS):

        image = Image.open(
            os.path.join(
                render_dir,
                f"view_{i}.png"
            )
        ).convert("RGB")

        image = transform(image)
        image = image.unsqueeze(0).to(DEVICE)

        with torch.no_grad():

            feat = dino.get_intermediate_layers(
                image,
                n=1
            )[0]

        view_features.append(feat.cpu())

    view_features = torch.stack(
        view_features,
        dim=0
    )

    descriptor = view_features.mean(
        dim=(0,1,2)
    )

    return descriptor


###################################################
# EXTRACT DESCRIPTORS
###################################################

descriptors = []

for idx in range(NUM_OBJECTS):

    print(f"\nProcessing object {idx}")

    sample = dataset[idx]

    src = sample[0]

    if hasattr(src, "numpy"):
        src = src.numpy()

    if src.shape[0] == 3:
        src = src.T

    desc = get_global_descriptor(
        src,
        idx
    )

    print(
        "Descriptor norm:",
        torch.norm(desc).item()
    )

    descriptors.append(desc)

###################################################
# COSINE SIMILARITY MATRIX
###################################################

print("\n")
print("="*60)
print("COSINE SIMILARITY MATRIX")
print("="*60)

descriptors = torch.stack(
    descriptors,
    dim=0
)

descriptors = torch.nn.functional.normalize(
    descriptors,
    dim=1
)

similarity = descriptors @ descriptors.T

print(similarity)

###################################################
# PRETTY PRINT
###################################################

print("\nPairwise similarities:\n")

for i in range(NUM_OBJECTS):

    for j in range(NUM_OBJECTS):

        print(
            f"{similarity[i,j]:.4f}",
            end=" "
        )

    print()