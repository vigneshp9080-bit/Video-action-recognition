from PIL import Image
import os

# Folders to check (you can add more classes)
folders = [
    "dataset/train/happy",
    "dataset/train/sad",
    "dataset/train/angry"
]

for folder in folders:
    print(f"Checking folder: {folder}")
    for f in os.listdir(folder):
        path = os.path.join(folder, f)
        try:
            img = Image.open(path).convert("RGB")
        except Exception:
            print("Bad image:", path)
            # Optionally, delete corrupted image automatically
            # os.remove(path)
folders = [
    "dataset/train/happy",
    "dataset/train/sad",
    "dataset/train/angry",
    "dataset/val/happy",
    "dataset/val/sad",
    "dataset/val/angry"
]
