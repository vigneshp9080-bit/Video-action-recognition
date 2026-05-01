import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms as T, models
from pathlib import Path
from PIL import Image
import cv2
import numpy as np
import os
from tqdm import tqdm
import argparse

# -----------------------
# Dataset: images + videos
# -----------------------
class CombinedDataset(Dataset):
    def __init__(self, root_dir, clip_len=16, transform_img=None, transform_video=None):
        self.root_dir = Path(root_dir)
        self.clip_len = clip_len
        self.img_paths, self.video_paths = [], []
        self.labels_img, self.labels_video = [], []

        classes = sorted([d.name for d in self.root_dir.iterdir() if d.is_dir()])
        self.class_to_idx = {c:i for i,c in enumerate(classes)}

        for cls in classes:
            cls_dir = self.root_dir / cls
            for f in cls_dir.iterdir():
                if f.suffix.lower() in [".jpg",".png"]:
                    self.img_paths.append(f)
                    self.labels_img.append(self.class_to_idx[cls])
                elif f.suffix.lower() in [".mp4",".avi"]:
                    self.video_paths.append(f)
                    self.labels_video.append(self.class_to_idx[cls])

        self.transform_img = transform_img or T.Compose([
            T.Resize((128,128)),
            T.ToTensor(),
            T.Normalize([0.485,0.456,0.406],[0.229,0.224,0.225])
        ])
        self.transform_video = transform_video or self.default_video_transform()

    def default_video_transform(self):
        def _transform(clip):
            tensors = []
            for frame in clip:
                img = Image.fromarray(frame)
                t = T.Resize((128,128))(img)
                t = T.ToTensor()(t)
                tensors.append(t)
            clip_tensor = torch.stack(tensors, dim=1)
            for i in range(clip_tensor.shape[1]):
                clip_tensor[:,i,:,:] = T.Normalize([0.485,0.456,0.406],[0.229,0.224,0.225])(clip_tensor[:,i,:,:])
            return clip_tensor
        return _transform

    def _read_video(self, path):
        cap = cv2.VideoCapture(str(path))
        frames = []
        while True:
            ret, frame = cap.read()
            if not ret: break
            frames.append(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
        cap.release()
        total = len(frames)
        if total==0: raise RuntimeError(f"No frames in {path}")
        if total >= self.clip_len:
            idx = np.linspace(0,total-1,self.clip_len,dtype=int)
        else:
            idx = list(range(total))
            while len(idx)<self.clip_len:
                idx.append(total-1)
        clip = [frames[i] for i in idx]
        return self.transform_video(clip)

    def __len__(self):
        return len(self.img_paths) + len(self.video_paths)

    def __getitem__(self, idx):
        if idx < len(self.img_paths):
            img = Image.open(self.img_paths[idx]).convert("RGB")
            img = self.transform_img(img)
            label = self.labels_img[idx]
            return "image", img, label
        else:
            v_idx = idx - len(self.img_paths)
            clip = self._read_video(self.video_paths[v_idx])
            label = self.labels_video[v_idx]
            return "video", clip, label

# -----------------------
# Training function
# -----------------------
def train(args):
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print("Using device:", device)

    train_ds = CombinedDataset(args.train_dir)
    val_ds = CombinedDataset(args.val_dir)

    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False)

    num_classes = len(train_ds.class_to_idx)
    print("Num classes:", num_classes)

    model_img = models.resnet18(weights=None)
    model_img.fc = nn.Linear(model_img.fc.in_features, num_classes)
    model_img = model_img.to(device)

    model_video = models.video.r3d_18(weights=None)
    model_video.fc = nn.Linear(model_video.fc.in_features, num_classes)
    model_video = model_video.to(device)

    criterion = nn.CrossEntropyLoss()
    optimizer_img = torch.optim.Adam(model_img.parameters(), lr=args.lr)
    optimizer_video = torch.optim.Adam(model_video.parameters(), lr=args.lr)

    best_acc = 0.0
    os.makedirs(args.save_dir, exist_ok=True)

    for epoch in range(1, args.epochs+1):
        print(f"\nEpoch {epoch}/{args.epochs}")
        model_img.train(); model_video.train()
        running_loss = 0.0; correct=0; total=0

        for typ, x, y in tqdm(train_loader):
            y = y.to(device)
            if typ[0]=="image":
                x = x.to(device)
                optimizer_img.zero_grad()
                out = model_img(x)
                loss = criterion(out, y)
                loss.backward()
                optimizer_img.step()
                preds = out.argmax(dim=1)
            else:
                x = x.to(device)
                optimizer_video.zero_grad()
                out = model_video(x)
                loss = criterion(out, y)
                loss.backward()
                optimizer_video.step()
                preds = out.argmax(dim=1)

            running_loss += loss.item() * y.size(0)
            correct += (preds==y).sum().item()
            total += y.size(0)

        train_loss = running_loss/total
        train_acc = correct/total
        print(f"Train Loss: {train_loss:.4f} Acc: {train_acc:.4f}")

        # Save checkpoint
        ckpt = {
            "model_img": model_img.state_dict(),
            "model_video": model_video.state_dict(),
            "num_classes": num_classes,
            "class_to_idx": train_ds.class_to_idx
        }
        torch.save(ckpt, os.path.join(args.save_dir,"best.pth"))

# -----------------------
# Evaluation
# -----------------------
def evaluate(args):
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print("Using device:", device)

    ds = CombinedDataset(args.val_dir)
    loader = DataLoader(ds, batch_size=args.batch_size, shuffle=False)

    ckpt = torch.load(os.path.join(args.save_dir,"best.pth"), map_location=device)
    num_classes = ckpt["num_classes"]
    class_to_idx = ckpt["class_to_idx"]
    idx_to_class = {v:k for k,v in class_to_idx.items()}

    model_img = models.resnet18(weights=None)
    model_img.fc = nn.Linear(model_img.fc.in_features, num_classes)
    model_img.load_state_dict(ckpt["model_img"])
    model_img = model_img.to(device)
    model_img.eval()

    model_video = models.video.r3d_18(weights=None)
    model_video.fc = nn.Linear(model_video.fc.in_features, num_classes)
    model_video.load_state_dict(ckpt["model_video"])
    model_video = model_video.to(device)
    model_video.eval()

    correct=0; total=0
    with torch.no_grad():
        for typ, x, y in loader:
            y = y.to(device)
            if typ[0]=="image":
                x = x.to(device)
                out = model_img(x)
            else:
                x = x.to(device)
                out = model_video(x)
            preds = out.argmax(dim=1)
            correct += (preds==y).sum().item()
            total += y.size(0)
    print("Validation Accuracy:", correct/total)

# -----------------------
# CLI
# -----------------------
if __name__=="__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--train_dir", default="dataset/train")
    parser.add_argument("--val_dir", default="dataset/val")
    parser.add_argument("--save_dir", default="checkpoints")
    parser.add_argument("--epochs", type=int, default=4)
    parser.add_argument("--batch_size", type=int, default=8)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--mode", choices=["train","eval"], default="train")
    args = parser.parse_args()

    if args.mode=="train":
        train(args)
    else:
        evaluate(args)
