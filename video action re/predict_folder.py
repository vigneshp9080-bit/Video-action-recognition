import torch
from torchvision import transforms as T
from PIL import Image
from pathlib import Path
import torch.nn as nn
import torchvision.models as models

# -----------------------------
# Config
# -----------------------------
checkpoint_path = "checkpoints/best.pth"
img_folder = Path("dataset/val")  # folder containing multiple images
device = "cuda" if torch.cuda.is_available() else "cpu"

# -----------------------------
# Automatically read class names
# -----------------------------
train_dir = Path("dataset/train")
class_names = sorted([d.name for d in train_dir.iterdir() if d.is_dir()])
num_classes = len(class_names)
print("Detected classes:", class_names)

# -----------------------------
# Load model
# -----------------------------
model = models.resnet18(weights=None)
model.fc = nn.Linear(model.fc.in_features, num_classes)

ckpt = torch.load(checkpoint_path, map_location=device)
model.load_state_dict(ckpt["model_state"])
model = model.to(device)
model.eval()

# -----------------------------
# Preprocess transform
# -----------------------------
transform = T.Compose([
    T.Resize((128, 128)),
    T.ToTensor(),
    T.Normalize(mean=[0.485,0.456,0.406], std=[0.229,0.224,0.225])
])

# -----------------------------
# Predict all images in folder
# -----------------------------
for img_path in img_folder.rglob("*.*"):  # all files recursively
    try:
        img = Image.open(img_path).convert("RGB")
        img_tensor = transform(img).unsqueeze(0).to(device)
        with torch.no_grad():
            outputs = model(img_tensor)
            pred = outputs.argmax(dim=1).item()
        print(f"{img_path.name} --> Predicted: {class_names[pred]}")
    except Exception as e:
        print(f"Skipped {img_path.name}: {e}")
