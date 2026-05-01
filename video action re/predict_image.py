import torch
from torchvision import transforms as T
from PIL import Image
import sys
from pathlib import Path
import torch.nn as nn
import torchvision.models as models

# -----------------------------
# Config
# -----------------------------
checkpoint_path = "checkpoints/best.pth"  # trained model
img_path = sys.argv[1] if len(sys.argv) > 1 else "dataset/val/happy/happy2.jpg"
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
# Preprocess image
# -----------------------------
transform = T.Compose([
    T.Resize((128, 128)),
    T.ToTensor(),
    T.Normalize(mean=[0.485,0.456,0.406], std=[0.229,0.224,0.225])
])

img = Image.open(img_path).convert("RGB")
img = transform(img).unsqueeze(0).to(device)

# -----------------------------
# Predict
# -----------------------------
with torch.no_grad():
    outputs = model(img)
    pred = outputs.argmax(dim=1).item()

print(f"Predicted class: {class_names[pred]}")
