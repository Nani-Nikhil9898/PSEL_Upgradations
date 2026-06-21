import os
import sys
import torch
import numpy as np

from PIL import Image
from torchvision import transforms

sys.path.append("..")

from data_utils import ModelNet40_Reg


############################################
# CONFIG
############################################

NUM_VIEWS = 8
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

print("Device:", DEVICE)


############################################
# LOAD DINO
############################################

print("Loading DINOv2...")

dino = torch.hub.load(
    "facebookresearch/dinov2",
    "dinov2_vitb14"
)

dino.eval()
dino.to(DEVICE)

print("DINO loaded.")


############################################
# IMAGE TRANSFORM
############################################

transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    )
])


############################################
# LOAD MODELNET SAMPLE
############################################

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


############################################
# RENDER VIEWS
############################################

os.makedirs("renders", exist_ok=True)

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt

for i in range(NUM_VIEWS):

    angle = (2 * np.pi * i) / NUM_VIEWS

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

print("Rendered views.")


############################################
# EXTRACT DINO FEATURES
############################################

all_view_features = []

for i in range(NUM_VIEWS):

    image = Image.open(
        f"renders/view_{i}.png"
    ).convert("RGB")

    image = transform(image)

    image = image.unsqueeze(0).to(DEVICE)

    with torch.no_grad():

        feat = dino.get_intermediate_layers(
            image,
            n=1
        )[0]

    print(
        f"View {i}:",
        feat.shape
    )

    all_view_features.append(
        feat.cpu()
    )


############################################
# GLOBAL DESCRIPTOR
############################################

all_view_features = torch.stack(
    all_view_features,
    dim=0
)

print(
    "\nAll views shape:",
    all_view_features.shape
)

# [8,1,256,768]

global_descriptor = all_view_features.mean(
    dim=(0,1,2)
)

print(
    "Global descriptor shape:",
    global_descriptor.shape
)

print(
    "Descriptor norm:",
    torch.norm(global_descriptor).item()
)


############################################
# SAVE
############################################

torch.save(
    global_descriptor,
    "global_descriptor.pt"
)

print(
    "\nSaved global_descriptor.pt"
)