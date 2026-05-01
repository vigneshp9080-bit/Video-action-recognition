# train_image_classification.py
"""
Train image classifier from folder structure:
dataset/train/<class>/*.jpg
dataset/val/<class>/*.jpg

Saves best checkpoint to checkpoints/best_image.pth
Generates confusion matrix png in logs/
"""
import os
from pathlib import Path
import argparse
from collections import Counter

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler
from torchvision import transforms, models
from torchvision.datasets import ImageFolder
from PIL import Image
import numpy as np
from tqdm import tqdm

# optional plotting
try:
    import matplotlib.pyplot as plt
    import seaborn as sns
    from sklearn.metrics import confusion_matrix, classification_report
    HAS_PLOTTING = True
except Exception:
    HAS_PLOTTING = False

def get_data_loaders(train_dir, val_dir, batch_size, num_workers, use_sampler=False):
    # basic transforms
    train_tf = transforms.Compose([
        transforms.RandomResizedCrop(224, scale=(0.8,1.0)),
        transforms.RandomHorizontalFlip(),
        transforms.ColorJitter(0.2,0.2,0.2,0.02),
        transforms.ToTensor(),
        transforms.Normalize([0.485,0.456,0.406],[0.229,0.224,0.225])
    ])
    val_tf = transforms.Compose([
        transforms.Resize((256,256)),
        transforms.CenterCrop(224),
        transforms.ToTensor(),
        transforms.Normalize([0.485,0.456,0.406],[0.229,0.224,0.225])
    ])

    train_ds = ImageFolder(train_dir, transform=train_tf)
    val_ds = ImageFolder(val_dir, transform=val_tf)

    sampler = None
    if use_sampler:
        # compute class weights inversely proportional to frequency
        counts = Counter([y for _, y in train_ds.samples])
        class_counts = [counts[i] for i in range(len(train_ds.classes))]
        weights_per_class = [1.0 / c if c>0 else 0.0 for c in class_counts]
        sample_weights = [weights_per_class[y] for _, y in train_ds.samples]
        sampler = WeightedRandomSampler(sample_weights, num_samples=len(sample_weights), replacement=True)

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=(sampler is None),
                              sampler=sampler, num_workers=num_workers, pin_memory=True)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False, num_workers=num_workers, pin_memory=True)
    return train_ds, val_ds, train_loader, val_loader

def build_model(num_classes, device, freeze_backbone=False):
    # pretrained ResNet18
    model = models.resnet18(weights=models.ResNet18_Weights.DEFAULT)
    model.fc = nn.Linear(model.fc.in_features, num_classes)
    if freeze_backbone:
        for n,p in model.named_parameters():
            if "fc" not in n:
                p.requires_grad = False
    return model.to(device)

def train(args):
    device = torch.device("cuda" if torch.cuda.is_available() and not args.force_cpu else "cpu")
    print("Device:", device)

    # create dirs
    Path(args.save_path).parent.mkdir(parents=True, exist_ok=True)
    Path("logs").mkdir(exist_ok=True)

    train_ds, val_ds, train_loader, val_loader = get_data_loaders(args.train_dir, args.val_dir,
                                                                  args.batch_size, args.num_workers,
                                                                  use_sampler=args.use_sampler)
    num_classes = len(train_ds.classes)
    print("Classes:", train_ds.classes)
    print("Num classes:", num_classes)

    model = build_model(num_classes, device, freeze_backbone=args.freeze_backbone)

    # compute class weights for loss (optional)
    counts = np.bincount([y for _, y in train_ds.samples], minlength=num_classes)
    class_weights = torch.tensor((1.0 / (counts + 1e-6)) * (counts.sum() / num_classes), dtype=torch.float32).to(device)
    criterion = nn.CrossEntropyLoss(weight=(class_weights if args.use_class_weights else None))

    optimizer = torch.optim.AdamW(filter(lambda p: p.requires_grad, model.parameters()),
                                  lr=args.lr, weight_decay=args.weight_decay)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='max', patience=3, factor=0.5)


    best_acc = 0.0
    for epoch in range(1, args.epochs + 1):
        model.train()
        running_loss = 0.0
        correct = 0
        total = 0
        pbar = tqdm(train_loader, desc=f"Train E{epoch}/{args.epochs}")
        for imgs, labels in pbar:
            imgs = imgs.to(device); labels = labels.to(device)
            optimizer.zero_grad()
            outputs = model(imgs)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()

            running_loss += loss.item() * imgs.size(0)
            preds = outputs.argmax(dim=1)
            correct += (preds == labels).sum().item()
            total += imgs.size(0)
            pbar.set_postfix(loss=running_loss/total if total else 0, acc=correct/total if total else 0)

        train_loss = running_loss / total
        train_acc = correct / total
        # validation
        model.eval()
        running_loss = 0.0
        correct = 0
        total = 0
        all_preds = []
        all_labels = []
        with torch.no_grad():
            for imgs, labels in tqdm(val_loader, desc="Val", leave=False):
                imgs = imgs.to(device); labels = labels.to(device)
                outputs = model(imgs)
                loss = criterion(outputs, labels)
                running_loss += loss.item() * imgs.size(0)
                preds = outputs.argmax(dim=1)
                correct += (preds == labels).sum().item()
                total += imgs.size(0)
                all_preds.extend(preds.cpu().numpy().tolist())
                all_labels.extend(labels.cpu().numpy().tolist())

        val_loss = running_loss / total if total else 0
        val_acc = correct / total if total else 0
        print(f"Epoch {epoch} train_loss={train_loss:.4f} train_acc={train_acc:.4f} val_loss={val_loss:.4f} val_acc={val_acc:.4f}")

        scheduler.step(val_acc)

        if val_acc > best_acc:
            best_acc = val_acc
            torch.save({
                "epoch": epoch,
                "model_state": model.state_dict(),
                "class_to_idx": train_ds.class_to_idx,
                "num_classes": num_classes
            }, args.save_path)
            print("Saved best checkpoint:", args.save_path)

    print("Training complete. Best val acc:", best_acc)

    # save final confusion matrix if plotting libs present
    if HAS_PLOTTING:
        cm = confusion_matrix(all_labels, all_preds)
        plt.figure(figsize=(10,8))
        sns.heatmap(cm, annot=True, fmt="d", xticklabels=train_ds.classes, yticklabels=train_ds.classes)
        plt.xlabel("Predicted"); plt.ylabel("True")
        plt.savefig("logs/confusion_matrix.png")
        print("Saved confusion matrix to logs/confusion_matrix.png")
        print(classification_report(all_labels, all_preds, target_names=train_ds.classes, zero_division=0))

def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--train_dir", default="dataset/train")
    p.add_argument("--val_dir", default="dataset/val")
    p.add_argument("--save_path", default="checkpoints/best_image.pth")
    p.add_argument("--epochs", type=int, default=20)
    p.add_argument("--batch_size", type=int, default=32)
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--num_workers", type=int, default=4)
    p.add_argument("--weight_decay", type=float, default=1e-4)
    p.add_argument("--freeze_backbone", action="store_true")
    p.add_argument("--use_sampler", action="store_true", help="use WeightedRandomSampler")
    p.add_argument("--use_class_weights", action="store_true", help="use class weights in loss")
    p.add_argument("--force_cpu", action="store_true", help="force cpu even if cuda available")
    return p.parse_args()

if __name__ == "__main__":
    args = parse_args()
    train(args)
