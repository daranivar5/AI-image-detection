import os
import numpy as np
import torch
import torch.nn as nn
from PIL import Image, ImageFile
import albumentations as A
from albumentations.pytorch import ToTensorV2
import timm
import warnings
import sys

# ---------------------------
# PIL Safety Fixes
# ---------------------------
ImageFile.LOAD_TRUNCATED_IMAGES = True
Image.MAX_IMAGE_PIXELS = None
warnings.filterwarnings("ignore", category=UserWarning, module="PIL")

# ---------------------------
# Config (YOUR PATHS ✅)
# ---------------------------
IMG_SIZE = 224
NUM_CLASSES = 2

MODEL_PATH = r"C:\Users\S Duraimurugan\Pictures\detect\Final_best_swin_model (1).pth"
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# ---------------------------
# Transforms (same as training)
# ---------------------------
test_transform = A.Compose([
    A.Resize(IMG_SIZE, IMG_SIZE),
    A.Normalize(mean=(0.5, 0.5, 0.5),
                std=(0.5, 0.5, 0.5)),
    ToTensorV2(),
])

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
# Load Model
# ---------------------------
if not os.path.exists(MODEL_PATH):
    raise FileNotFoundError(f"Model file not found: {MODEL_PATH}")

model = SwinClassifier(num_classes=NUM_CLASSES)

state_dict = torch.load(
    MODEL_PATH,
    map_location=DEVICE,
    weights_only=False
)

model.load_state_dict(state_dict)
model.to(DEVICE)
model.eval()

print("[INFO] Model loaded successfully")

# ---------------------------
# Prediction Function
# ---------------------------
def predict_image(image_path):
    if not os.path.exists(image_path):
        raise FileNotFoundError(f"Image not found: {image_path}")

    image = Image.open(image_path).convert("RGB")
    image = np.array(image)

    image = test_transform(image=image)["image"]
    image = image.unsqueeze(0).to(DEVICE)

    with torch.no_grad():
        outputs = model(image)

        # Handle Swin 4D outputs
        if outputs.dim() == 4:
            outputs = outputs.flatten(1)

        probs = torch.softmax(outputs, dim=1)
        conf, pred = torch.max(probs, 1)

    label = "Fake" if pred.item() == 0 else "Real"
    confidence = conf.item()

    return label, confidence

# ---------------------------
# Main
# ---------------------------
if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: python predict.py <image_path>")
        sys.exit(0)

    image_path = sys.argv[1]

    label, confidence = predict_image(image_path)

    print("\n[RESULT] Prediction")
    print(f"Image      : {image_path}")
    print(f"Class      : {label}")
    print(f"Confidence : {confidence:.4f}")
