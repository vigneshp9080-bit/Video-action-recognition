# run_image_recognition.py
"""
Single-file Image Emotion Recognition runner.

Usage examples (PowerShell / terminal):
  # check dataset folder or CSV
  python run_image_recognition.py check --img_dir dataset/train

  # train for 4 epochs
  python run_image_recognition.py train --img_dir dataset/train --val_dir dataset/val --epochs 4 --batch_size 16

  # evaluate saved checkpoint
  python run_image_recognition.py eval --img_dir dataset/val --checkpoint checkpoints/best.pth

Requirements:
  pip install torch torchvision pillow tqdm pandas
  (optional for plotting) pip install matplotlib seaborn scikit-learn
"""

import argparse
import sys
import os
from pathlib import Path
import warnings

# core
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms as T, models
from PIL import Image
import pandas as pd
from tqdm import tqdm

# optional plotting
try:
    import matplotlib.pyplot as plt
    import seaborn as sns
    from sklearn.metrics import classification_report, confusion_matrix
    HAS_PLOTTING = True
except:
    HAS_PLOTTING = False

# -----------------------
# Dataset
# -----------------------
class ImageDataset(Dataset):
    def __init__(self, csv_path=None, img_dir=None, transform=None, verbose=True):
        self.verbose = verbose
        if csv_path:
            df = pd.read_csv(csv_path)
            df.columns = df.columns.str.lower()
            if 'image_path' not in df.columns or 'label' not in df.columns:
                raise RuntimeError("CSV must have 'image_path' and 'label' columns")
            self.paths = df['image_path'].tolist()
            self.labels = pd.Categorical(df['label']).codes
        elif img_dir:
            img_dir = Path(img_dir)
            if not img_dir.exists():
                raise FileNotFoundError(f"{img_dir} does not exist")
            self.paths, self.labels = [], []
            classes = sorted([d.name for d in img_dir.iterdir() if d.is_dir()])
            self.class2idx = {c:i for i,c in enumerate(classes)}
            for c in classes:
                for f in (img_dir/c).glob("*.*"):
                    self.paths.append(str(f))
                    self.labels.append(self.class2idx[c])
        else:
            raise ValueError("Provide either csv_path or img_dir")

        self.transform = transform or T.Compose([
            T.Resize((128,128)),
            T.ToTensor(),
            T.Normalize(mean=[0.485,0.456,0.406], std=[0.229,0.224,0.225])
        ])

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, idx):
        img = Image.open(self.paths[idx]).convert('RGB')
        if self.transform:
            img = self.transform(img)
        label = self.labels[idx]
        return img, label

# -----------------------
# Model
# -----------------------
def build_model(num_classes, device, freeze_backbone=False):
    model = models.resnet18(pretrained=True)
    in_feats = model.fc.in_features
    model.fc = nn.Linear(in_feats, num_classes)
    if freeze_backbone:
        for name, p in model.named_parameters():
            if "fc" not in name:
                p.requires_grad = False
    return model.to(device)

# -----------------------
# Utilities
# -----------------------
def make_dataloader(img_dir, batch_size, shuffle, num_workers, pin_memory):
    ds = ImageDataset(img_dir=img_dir)
    loader = DataLoader(ds, batch_size=batch_size, shuffle=shuffle,
                        num_workers=num_workers, pin_memory=pin_memory)
    return ds, loader

# -----------------------
# Train / Eval / Check
# -----------------------
def train(args):
    device = args.device if args.device else ("cuda" if torch.cuda.is_available() else "cpu")
    print("Using device:", device)
    pin_memory = ("cuda" in str(device).lower())

    train_ds, train_loader = make_dataloader(args.img_dir, args.batch_size, True, args.num_workers, pin_memory)
    val_ds, val_loader = make_dataloader(args.val_dir, args.batch_size, False, args.num_workers, pin_memory)

    num_classes = len(set(train_ds.labels))
    print("Num classes:", num_classes)

    model = build_model(num_classes, device, args.freeze_backbone)
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(filter(lambda p: p.requires_grad, model.parameters()), lr=args.lr)

    best_acc = 0.0
    os.makedirs(Path(args.save_path).parent, exist_ok=True)

    for epoch in range(1, args.epochs + 1):
        print(f"\nEpoch {epoch}/{args.epochs}")
        # Training
        model.train()
        running_loss, correct, total = 0.0, 0, 0
        for inputs, targets in tqdm(train_loader, desc="train", leave=False):
            inputs, targets = inputs.to(device), targets.to(device)
            optimizer.zero_grad()
            outputs = model(inputs)
            loss = criterion(outputs, targets)
            loss.backward()
            optimizer.step()
            running_loss += loss.item() * inputs.size(0)
            correct += (outputs.argmax(1) == targets).sum().item()
            total += inputs.size(0)
        train_loss, train_acc = running_loss/total, correct/total

        # Validation
        model.eval()
        running_loss, correct, total = 0.0, 0, 0
        with torch.no_grad():
            for inputs, targets in tqdm(val_loader, desc="val", leave=False):
                inputs, targets = inputs.to(device), targets.to(device)
                outputs = model(inputs)
                loss = criterion(outputs, targets)
                running_loss += loss.item() * inputs.size(0)
                correct += (outputs.argmax(1) == targets).sum().item()
                total += inputs.size(0)
        val_loss, val_acc = running_loss/total, correct/total

        print(f"Train loss: {train_loss:.4f} acc: {train_acc:.4f}")
        print(f"Val   loss: {val_loss:.4f} acc: {val_acc:.4f}")

        if val_acc > best_acc:
            best_acc = val_acc
            torch.save({
                "epoch": epoch,
                "model_state": model.state_dict(),
                "optimizer_state": optimizer.state_dict(),
                "num_classes": num_classes
            }, args.save_path)
            print("Saved best checkpoint:", args.save_path)

def evaluate(args):
    device = args.device if args.device else ("cuda" if torch.cuda.is_available() else "cpu")
    print("Using device:", device)
    pin_memory = ("cuda" in str(device).lower())

    ds = ImageDataset(img_dir=args.img_dir)
    loader = DataLoader(ds, batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers, pin_memory=pin_memory)

    ckpt = torch.load(args.checkpoint, map_location=device)
    num_classes = ckpt.get("num_classes", len(set(ds.labels)))

    model = build_model(num_classes, device, freeze_backbone=False)
    model.load_state_dict(ckpt["model_state"])
    model.eval()

    all_preds, all_labels = [], []
    with torch.no_grad():
        for inputs, labels in tqdm(loader, desc="eval", leave=False):
            inputs = inputs.to(device)
            outputs = model(inputs)
            preds = outputs.argmax(dim=1).cpu().numpy()
            all_preds.extend(preds.tolist())
            all_labels.extend(labels.numpy().tolist())

    import numpy as np
    acc = np.mean(np.array(all_preds) == np.array(all_labels))
    print("Overall accuracy:", acc)

    if HAS_PLOTTING:
        names = list(set(ds.labels))
        try:
            print("Classification report:")
            print(classification_report(all_labels, all_preds, target_names=[str(i) for i in names], zero_division=0))
            cm = confusion_matrix(all_labels, all_preds)
            plt.figure(figsize=(8,6))
            sns.heatmap(cm, annot=True, fmt="d", xticklabels=names, yticklabels=names)
            plt.xlabel("Predicted")
            plt.ylabel("True")
            out = Path("logs/confusion_matrix.png")
            out.parent.mkdir(parents=True, exist_ok=True)
            plt.savefig(out)
            print("Saved confusion matrix to", out)
        except Exception as e:
            print("Could not produce report/plot:", e)
    else:
        print("Plotting libs not available; install matplotlib,seaborn,scikit-learn for detailed report.")

def check_dataset(args):
    if args.img_dir:
        img_dir = Path(args.img_dir)
        print(f"Checking dataset folder: {img_dir}")
        for c in sorted([d.name for d in img_dir.iterdir() if d.is_dir()]):
            n = len(list((img_dir/c).glob("*.*")))
            print(f"  Class '{c}': {n} images")

# -----------------------
# CLI
# -----------------------
def parse_args():
    parser = argparse.ArgumentParser(description="Image Emotion Recognition runner")
    sub = parser.add_subparsers(dest="cmd")
    # check
    p_check = sub.add_parser("check")
    p_check.add_argument("--img_dir", default="dataset/train")
    # train
    p_train = sub.add_parser("train")
    p_train.add_argument("--img_dir", default="dataset/train")
    p_train.add_argument("--val_dir", default="dataset/val")
    p_train.add_argument("--epochs", type=int, default=4)
    p_train.add_argument("--batch_size", type=int, default=16)
    p_train.add_argument("--lr", type=float, default=1e-4)
    p_train.add_argument("--num_workers", type=int, default=0)
    p_train.add_argument("--device", default=None)
    p_train.add_argument("--save_path", default="checkpoints/best.pth")
    p_train.add_argument("--freeze_backbone", action="store_true")
    # eval
    p_eval = sub.add_parser("eval")
    p_eval.add_argument("--img_dir", default="dataset/val")
    p_eval.add_argument("--checkpoint", default="checkpoints/best.pth")
    p_eval.add_argument("--batch_size", type=int, default=16)
    p_eval.add_argument("--num_workers", type=int, default=0)
    p_eval.add_argument("--device", default=None)

    args = parser.parse_args()
    if args.cmd is None:
        parser.print_help()
        sys.exit(0)
    return args

if __name__ == "__main__":
    args = parse_args()
    if args.cmd == "check":
        check_dataset(args)
    elif args.cmd == "train":
        train(args)
    elif args.cmd == "eval":
        evaluate(args)
    else:
        print("Unknown command. Use check/train/eval.")
