import os
import sys
import numpy as np

from PIL import Image

sys.path.append("..")

from data_utils import ModelNet40_Reg


############################################
# CONFIG
############################################

IMAGE_SIZE = 224

os.makedirs("controlled_render", exist_ok=True)


############################################
# LOAD POINT CLOUD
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
# ROTATE ONE VIEW
############################################

angle = np.pi / 4

R = np.array([
    [np.cos(angle), 0, np.sin(angle)],
    [0, 1, 0],
    [-np.sin(angle), 0, np.cos(angle)]
])

pts = src @ R.T

x = pts[:, 0]
y = pts[:, 1]


############################################
# NORMALIZE TO IMAGE SPACE
############################################

x_min = x.min()
x_max = x.max()

y_min = y.min()
y_max = y.max()

x_norm = (x - x_min) / (x_max - x_min + 1e-8)
y_norm = (y - y_min) / (y_max - y_min + 1e-8)

pixel_x = (x_norm * (IMAGE_SIZE - 1)).astype(np.int32)
pixel_y = (y_norm * (IMAGE_SIZE - 1)).astype(np.int32)

point_pixels = np.stack(
    [pixel_x, pixel_y],
    axis=1
)

print("Point pixels:", point_pixels.shape)


############################################
# CREATE IMAGE
############################################

image = np.zeros(
    (IMAGE_SIZE, IMAGE_SIZE),
    dtype=np.uint8
)

for px, py in point_pixels:

    image[
        IMAGE_SIZE - 1 - py,
        px
    ] = 255


############################################
# SAVE IMAGE
############################################

img = Image.fromarray(image)

img.save(
    "controlled_render/view.png"
)

np.save(
    "controlled_render/point_pixels.npy",
    point_pixels
)

print("Saved image.")
print("Saved point_pixels.npy")

print(
    "Example point mapping:"
)

for i in range(5):

    print(
        f"Point {i} -> {point_pixels[i]}"
    )