import os
import sys
import numpy as np
import torch

from PIL import Image
from torchvision import transforms

sys.path.append("..")

from data_utils import ModelNet40_Reg


#################################################
# CONFIG
#################################################

NUM_VIEWS = 8
IMAGE_SIZE = 224

# Change to None for full dataset
MAX_OBJECTS = 10

SAVE_DIR = "../dino_bank/train"

os.makedirs(SAVE_DIR, exist_ok=True)

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

print("Device:", DEVICE)

#################################################
# LOAD DINO
#################################################

print("Loading DINOv2...")

dino = torch.hub.load(
    "facebookresearch/dinov2",
    "dinov2_vitb14"
)

dino.eval()
dino.to(DEVICE)

print("DINO loaded.")

#################################################
# IMAGE TRANSFORM
#################################################

transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    )
])

#################################################
# DATASET
#################################################

dataset = ModelNet40_Reg(
    num_subsampled_rate=0.5,
    partition='train',
    noise=False,
    partial_source=False,
    unseen=False
)

num_objects = len(dataset)

if MAX_OBJECTS is not None:
    num_objects = min(num_objects, MAX_OBJECTS)

print("Objects to process:", num_objects)

#################################################
# FEATURE EXTRACTION
#################################################

for obj_idx in range(num_objects):

    print(f"\n[{obj_idx+1}/{num_objects}]")

    #################################################
    # CANONICAL POINT CLOUD
    #################################################

    points = dataset.data[obj_idx][:1024]

    all_view_features = []

    #################################################
    # MULTI VIEW
    #################################################

    for view_id in range(NUM_VIEWS):

        angle = 2 * np.pi * view_id / NUM_VIEWS

        R = np.array([
            [np.cos(angle), 0, np.sin(angle)],
            [0, 1, 0],
            [-np.sin(angle), 0, np.cos(angle)]
        ])

        pts = points @ R.T

        #################################################
        # PROJECT TO IMAGE
        #################################################

        x = pts[:, 0]
        y = pts[:, 1]

        x_min = x.min()
        x_max = x.max()

        y_min = y.min()
        y_max = y.max()

        x_norm = (x - x_min) / (x_max - x_min + 1e-8)
        y_norm = (y - y_min) / (y_max - y_min + 1e-8)

        pixel_x = (
            x_norm * (IMAGE_SIZE - 1)
        ).astype(np.int32)

        pixel_y = (
            y_norm * (IMAGE_SIZE - 1)
        ).astype(np.int32)

        point_pixels = np.stack(
            [pixel_x, pixel_y],
            axis=1
        )

        #################################################
        # RENDER IMAGE
        #################################################

        image = np.zeros(
            (IMAGE_SIZE, IMAGE_SIZE),
            dtype=np.uint8
        )

        for px, py in point_pixels:

            image[
                IMAGE_SIZE - 1 - py,
                px
            ] = 255

        image = Image.fromarray(
            image
        ).convert("RGB")

        #################################################
        # DINO
        #################################################

        image_tensor = transform(image)

        image_tensor = image_tensor.unsqueeze(0).to(DEVICE)

        with torch.no_grad():

            tokens = dino.get_intermediate_layers(
                image_tensor,
                n=1
            )[0]

        tokens = tokens.squeeze(0).cpu()

        #################################################
        # PATCH ASSIGNMENT
        #################################################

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

        all_view_features.append(
            point_features
        )

    #################################################
    # MULTI VIEW AGGREGATION
    #################################################

    all_view_features = torch.stack(
        all_view_features,
        dim=0
    )

    final_features = all_view_features.mean(
        dim=0
    )

    #################################################
    # SAVE AS FLOAT16
    #################################################

    final_features = final_features.half()

    save_path = os.path.join(
        SAVE_DIR,
        f"{obj_idx}.pt"
    )

    torch.save(
        final_features,
        save_path
    )

    print(
        final_features.shape,
        final_features.dtype
    )

print("\nFinished.")