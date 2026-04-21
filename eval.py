import os
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from PIL import Image, ImageFile
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import confusion_matrix, classification_report
import warnings

import albumentations as A
from albumentations.pytorch import ToTensorV2
import timm
from torchvision.datasets import ImageFolder

# ---------------------------
# PIL Safety Fixes ✅
# ---------------------------
ImageFile.LOAD_TRUNCATED_IMAGES = True
Image.MAX_IMAGE_PIXELS = None
warnings.filterwarnings("ignore", category=UserWarning, module="PIL")
warnings.filterwarnings("ignore", category=Image.DecompressionBombWarning)

# ---------------------------
# Config (YOUR PATHS ✅)
# ---------------------------
IMG_SIZE = 224
BATCH_SIZE = 32
NUM_CLASSES = 2

TEST_DATA_DIR = r"C:\Users\S Duraimurugan\Pictures\detect\test"
MODEL_PATH = r"C:\Users\S Duraimurugan\Pictures\detect\Final_best_swin_model (1).pth"

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"[INFO] Using device: {DEVICE}")

# ---------------------------
# Transforms
# ---------------------------
test_transform = A.Compose([
    A.Resize(IMG_SIZE, IMG_SIZE),
    A.Normalize(mean=(0.5, 0.5, 0.5),
                std=(0.5, 0.5, 0.5)),
    ToTensorV2(),
])

# ---------------------------
# Robust Custom Dataset
# ---------------------------
class CustomDataset(ImageFolder):
    def __init__(self, root, transform=None):
        super().__init__(root, transform=None)
        self.transform = transform

    def __getitem__(self, index):
        path, label = self.samples[index]
        try:
            image = Image.open(path).convert("RGB")
            image = np.array(image)

            if self.transform:
                image = self.transform(image=image)["image"]

            return image, label

        except Exception as e:
            # Skip corrupted image safely
            print(f"[WARN] Skipping corrupted image: {path}")
            # Return a different valid sample instead
            new_index = (index + 1) % len(self.samples)
            return self.__getitem__(new_index)

# ---------------------------
# Swin Model Definition
# ---------------------------
class SwinClassifier(nn.Module):
    def __init__(self, num_classes=2):
        super(SwinClassifier, self).__init__()
        self.model = timm.create_model(
            "swin_tiny_patch4_window7_224",
            pretrained=False
        )
        self.model.head = nn.Linear(self.model.head.in_features, num_classes)

    def forward(self, x):
        return self.model(x)

# ---------------------------
# Load Dataset
# ---------------------------
if not os.path.exists(TEST_DATA_DIR):
    raise FileNotFoundError(f"Test dataset folder not found: {TEST_DATA_DIR}")

test_dataset = CustomDataset(
    root=TEST_DATA_DIR,
    transform=test_transform
)

test_loader = DataLoader(
    test_dataset,
    batch_size=BATCH_SIZE,
    shuffle=False,
    num_workers=0   # Windows-safe
)

print(f"[INFO] Loaded {len(test_dataset)} test images")
print(f"[INFO] Classes (from folder): {test_dataset.classes}")

idx_to_class = {i: c for i, c in enumerate(test_dataset.classes)}
print(f"[INFO] Class index mapping: {idx_to_class}")

# ---------------------------
# Load Model
# ---------------------------
if not os.path.exists(MODEL_PATH):
    raise FileNotFoundError(f"Model file not found: {MODEL_PATH}")

model = SwinClassifier(num_classes=NUM_CLASSES)

state_dict = torch.load(
    MODEL_PATH,
    map_location=DEVICE,
    weights_only=False   # Kaggle-saved model
)

model.load_state_dict(state_dict)
model.to(DEVICE)
model.eval()

print("[INFO] Model loaded successfully")

# ---------------------------
# Evaluation
# ---------------------------
y_true = []
y_pred = []

correct = 0
total = 0

with torch.no_grad():
    for images, labels in test_loader:
        images = images.to(DEVICE)
        labels = labels.to(DEVICE)

        outputs = model(images)

        # Handle Swin 4D outputs
        if outputs.dim() == 4:
            outputs = outputs.flatten(1)

        _, predicted = torch.max(outputs, 1)

        correct += (predicted == labels).sum().item()
        total += labels.size(0)

        y_true.extend(labels.cpu().numpy())
        y_pred.extend(predicted.cpu().numpy())

accuracy = correct / total
print(f"\n[RESULT] Final Test Accuracy: {accuracy:.4f}")

# ---------------------------
# Classification Report
# ---------------------------
target_names = [idx_to_class[i].capitalize() for i in range(NUM_CLASSES)]

print("\n[RESULT] Classification Report:")
print(classification_report(
    y_true,
    y_pred,
    target_names=target_names
))

# ---------------------------
# Confusion Matrix
# ---------------------------
cm = confusion_matrix(y_true, y_pred)

plt.figure(figsize=(6, 5))
sns.heatmap(
    cm,
    annot=True,
    fmt="d",
    cmap="Blues",
    xticklabels=target_names,
    yticklabels=target_names
)
plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.title("Confusion Matrix: Real vs Fake")
plt.tight_layout()
plt.savefig("confusion_matrix.png")
plt.show()

print("[INFO] Confusion matrix saved as confusion_matrix.png")
print("\n[INFO] Evaluation complete.")
