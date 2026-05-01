import torch
from torchvision import transforms as T
from PIL import Image
import cv2
from pathlib import Path
import torch.nn as nn
import torchvision.models as models

# -----------------------------
# Config
# -----------------------------
checkpoint_path = "checkpoints/best.pth"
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
# Transform for camera frames
# -----------------------------
transform = T.Compose([
    T.Resize((128, 128)),
    T.ToTensor(),
    T.Normalize(mean=[0.485,0.456,0.406], std=[0.229,0.224,0.225])
])

# -----------------------------
# Open webcam
# -----------------------------
cap = cv2.VideoCapture(0)
if not cap.isOpened():
    print("Cannot open camera")
    exit()

while True:
    ret, frame = cap.read()
    if not ret:
        break

    # Convert BGR to RGB
    img = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    img_pil = Image.fromarray(img)
    img_tensor = transform(img_pil).unsqueeze(0).to(device)

    # Predict
    with torch.no_grad():
        outputs = model(img_tensor)
        pred = outputs.argmax(dim=1).item()
        label = class_names[pred]

    # Display prediction on the frame
    cv2.putText(frame, f"Prediction: {label}", (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
    cv2.imshow("Live Emotion Detection", frame)

    # Press 'q' to quit
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
