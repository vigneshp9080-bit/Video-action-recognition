# eval_full.py
import torch, json, numpy as np
from pathlib import Path
from torchvision import transforms as T, models
from PIL import Image
from sklearn.metrics import classification_report, confusion_matrix
import os
import argparse

parser = argparse.ArgumentParser()
parser.add_argument("--val_dir", default="dataset/val")
parser.add_argument("--checkpoint", default="checkpoints/best.pth")
parser.add_argument("--batch_size", type=int, default=16)
parser.add_argument("--device", default=None)
args = parser.parse_args()

device = args.device if args.device else ("cuda" if torch.cuda.is_available() else "cpu")
print("Device:", device)

# build class list from val_dir subfolders
val_dir = Path(args.val_dir)
classes = sorted([d.name for d in val_dir.iterdir() if d.is_dir()])
print("Classes:", classes)

# simple image loader
transform = T.Compose([T.Resize((128,128)), T.ToTensor(),
                       T.Normalize([0.485,0.456,0.406],[0.229,0.224,0.225])])

paths, labels = [], []
for i, c in enumerate(classes):
    p = val_dir / c
    for f in p.glob("*"):
        if f.suffix.lower() in [".jpg", ".jpeg", ".png", ".bmp"]:
            paths.append(str(f))
            labels.append(i)

print("Total val images:", len(paths))
if len(paths) == 0:
    raise SystemExit("No images found in val dir")

# load model (assume resnet18-like checkpoint)
ckpt = torch.load(args.checkpoint, map_location=device)
num_classes = ckpt.get("num_classes", len(classes))
model = models.resnet18(weights=None)
model.fc = torch.nn.Linear(model.fc.in_features, num_classes)
model.load_state_dict(ckpt.get("model_state", ckpt.get("model_img", ckpt)))
model = model.to(device)
model.eval()

# inference loop (batch simple)
all_preds, all_labels = [], []
with torch.no_grad():
    for i in range(0, len(paths), args.batch_size):
        batch_paths = paths[i:i+args.batch_size]
        imgs = []
        for p in batch_paths:
            img = Image.open(p).convert("RGB")
            imgs.append(transform(img))
        x = torch.stack(imgs).to(device)
        out = model(x)
        preds = out.argmax(1).cpu().numpy().tolist()
        all_preds.extend(preds)
        all_labels.extend(labels[i:i+len(batch_paths)])

# report
acc = (np.array(all_preds) == np.array(all_labels)).mean()
print(f"\nOverall accuracy: {acc:.4f}\n")
print("Classification report:")
print(classification_report(all_labels, all_preds, target_names=classes, zero_division=0))
cm = confusion_matrix(all_labels, all_preds)
print("Confusion matrix (rows=true, cols=pred):")
print(cm.tolist())

# save report
out = Path("reports")
out.mkdir(exist_ok=True)
import json
json.dump({
    "accuracy": float(acc),
    "classes": classes,
    "confusion_matrix": cm.tolist()
}, open(out/"eval_report.json","w"), indent=2)
print("Saved report to", out/"eval_report.json")
