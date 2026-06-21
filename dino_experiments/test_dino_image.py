import torch
from PIL import Image
from torchvision import transforms

device = "cuda" if torch.cuda.is_available() else "cpu"

print("Loading DINOv2...")

model = torch.hub.load(
    "facebookresearch/dinov2",
    "dinov2_vitb14"
)

model.eval()
model.to(device)

print("Loaded.")

transform = transforms.Compose([
    transforms.Resize((224,224)),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485,0.456,0.406],
        std=[0.229,0.224,0.225]
    )
])

# use any image on your machine
img = Image.new("RGB", (224,224), color="white")

img = transform(img).unsqueeze(0).to(device)

with torch.no_grad():

    feat = model.get_intermediate_layers(
        img,
        n=1
    )[0]

print("Feature shape:", feat.shape)