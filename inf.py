import torch
import numpy as np
from PIL import Image
import albumentations as A
from albumentations.pytorch import ToTensorV2

from model import SwinClassifier
from config import IMG_SIZE, BEST_MODEL_FILE

CLASS_NAMES = ["fake", "real"]

transform = A.Compose([
    A.Resize(IMG_SIZE, IMG_SIZE),
    A.Normalize(mean=(0.5, 0.5, 0.5),
                std=(0.5, 0.5, 0.5)),
    ToTensorV2(),
])


def predict_image(image_path):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    model = SwinClassifier()
    model.load_state_dict(torch.load(BEST_MODEL_FILE, map_location=device))
    model.to(device)
    model.eval()

    image = Image.open(image_path).convert("RGB")
    image = np.array(image)
    image = transform(image=image)["image"]
    image = image.unsqueeze(0).to(device)

    with torch.no_grad():
        outputs = model(image)
        probs = torch.softmax(outputs, dim=1)
        conf, pred = torch.max(probs, 1)

    label = CLASS_NAMES[pred.item()]
    confidence = conf.item()

    print(f"Prediction: {label}")
    print(f"Confidence: {confidence:.4f}")


if __name__ == "__main__":
    predict_image("sample.jpg")
