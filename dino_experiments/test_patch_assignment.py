import numpy as np
import torch

from PIL import Image
from torchvision import transforms


###################################################
# CONFIG
###################################################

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
# LOAD IMAGE
###################################################

image = Image.open(
    "controlled_render/view.png"
).convert("RGB")

transform = transforms.Compose([
    transforms.Resize((224,224)),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485,0.456,0.406],
        std=[0.229,0.224,0.225]
    )
])

image_tensor = transform(image)

image_tensor = image_tensor.unsqueeze(0).to(DEVICE)

###################################################
# EXTRACT TOKENS
###################################################

with torch.no_grad():

    tokens = dino.get_intermediate_layers(
        image_tensor,
        n=1
    )[0]

tokens = tokens.squeeze(0).cpu()

print("Token shape:", tokens.shape)

# should be:
# [256,768]

###################################################
# LOAD POINT PIXELS
###################################################

point_pixels = np.load(
    "controlled_render/point_pixels.npy"
)

print(
    "Point pixels:",
    point_pixels.shape
)

###################################################
# ASSIGN TOKENS TO POINTS
###################################################

point_features = []

for px, py in point_pixels:

    patch_x = min(px // 14, 15)
    patch_y = min(py // 14, 15)

    token_id = patch_y * 16 + patch_x

    point_features.append(
        tokens[token_id]
    )

point_features = torch.stack(
    point_features,
    dim=0
)

print(
    "Point feature shape:",
    point_features.shape
)

###################################################
# SAVE
###################################################

torch.save(
    point_features,
    "controlled_render/point_features.pt"
)

print(
    "Saved point_features.pt"
)

###################################################
# SANITY CHECK
###################################################

for i in range(5):

    norm = torch.norm(
        point_features[i]
    ).item()

    print(
        f"Point {i} feature norm:",
        norm
    )