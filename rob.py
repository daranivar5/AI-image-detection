import torch
import torch.nn as nn
import torch.optim as optim
from torchvision import transforms
from torchvision.datasets import ImageFolder
import timm
from tqdm import tqdm
from PIL import ImageFile

# -------------------- FIXES --------------------
ImageFile.LOAD_TRUNCATED_IMAGES = True

# -------------------- CONFIG --------------------
IMG_SIZE = 224
BATCH_SIZE = 8
EPOCHS = 5
LR = 1e-4
EPSILON = 0.03
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

print("Using device:", DEVICE)
if DEVICE.type == "cuda":
    print("GPU:", torch.cuda.get_device_name(0))

TRAIN_DIR = r"C:\Users\S Duraimurugan\Pictures\detect\data_split\train"
VAL_DIR   = r"C:\Users\S Duraimurugan\Pictures\detect\data_split\test"

# -------------------- SAFE DATASET --------------------
class SafeImageFolder(ImageFolder):
    def __getitem__(self, index):
        try:
            return super().__getitem__(index)
        except Exception:
            return self.__getitem__((index + 1) % len(self))

# -------------------- RGB FIX (NO LAMBDA) --------------------
def to_rgb(img):
    return img.convert("RGB")

# -------------------- TRANSFORMS --------------------
transform = transforms.Compose([
    transforms.Lambda(to_rgb),   # safe (not anonymous)
    transforms.Resize((IMG_SIZE, IMG_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize([0.5]*3, [0.5]*3)
])

# -------------------- DATA --------------------
train_data = SafeImageFolder(TRAIN_DIR, transform=transform)
val_data   = SafeImageFolder(VAL_DIR, transform=transform)

# ⚠️ num_workers = 0 (NO multiprocessing issues)
train_loader = torch.utils.data.DataLoader(
    train_data, batch_size=BATCH_SIZE, shuffle=True, num_workers=0
)

val_loader = torch.utils.data.DataLoader(
    val_data, batch_size=BATCH_SIZE, num_workers=0
)

print("Classes:", train_data.classes)

# -------------------- MODEL --------------------
model = timm.create_model("swin_tiny_patch4_window7_224", pretrained=True)
model.head = nn.Linear(model.head.in_features, 2)
model.to(DEVICE)

# -------------------- LOSS & OPT --------------------
criterion = nn.CrossEntropyLoss()
optimizer = optim.AdamW(model.parameters(), lr=LR)

# -------------------- FGSM --------------------
def fgsm_attack(x, y, model, epsilon):
    x.requires_grad = True

    outputs = model(x)
    if outputs.dim() == 4:
        outputs = outputs.flatten(1)

    loss = criterion(outputs, y)

    model.zero_grad()
    loss.backward()

    x_adv = x + epsilon * x.grad.sign()
    x_adv = torch.clamp(x_adv, -1, 1)

    return x_adv.detach()

# -------------------- TRAIN --------------------
def train():
    model.train()

    for epoch in range(EPOCHS):
        total_loss = 0

        loop = tqdm(train_loader, desc=f"Epoch {epoch+1}/{EPOCHS}")

        for images, labels in loop:
            images = images.to(DEVICE)
            labels = labels.to(DEVICE)

            # ---- CLEAN ----
            outputs = model(images)
            if outputs.dim() == 4:
                outputs = outputs.flatten(1)

            loss_clean = criterion(outputs, labels)

            # ---- ADVERSARIAL ----
            images_adv = fgsm_attack(images, labels, model, EPSILON)

            outputs_adv = model(images_adv)
            if outputs_adv.dim() == 4:
                outputs_adv = outputs_adv.flatten(1)

            loss_adv = criterion(outputs_adv, labels)

            # ---- COMBINE ----
            loss = 0.5 * loss_clean + 0.5 * loss_adv

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            total_loss += loss.item()
            loop.set_postfix(loss=loss.item())

        print(f"\nEpoch {epoch+1} Loss: {total_loss/len(train_loader):.4f}")
        validate()

    torch.save(model.state_dict(), "robust_swin_model.pth")
    print("✅ Model saved as robust_swin_model.pth")

# -------------------- VALIDATE --------------------
def validate():
    model.eval()
    correct = 0
    total = 0

    with torch.no_grad():
        for images, labels in val_loader:
            images = images.to(DEVICE)
            labels = labels.to(DEVICE)

            outputs = model(images)
            if outputs.dim() == 4:
                outputs = outputs.flatten(1)

            _, preds = torch.max(outputs, 1)

            correct += (preds == labels).sum().item()
            total += labels.size(0)

    acc = 100 * correct / total
    print(f"Validation Accuracy: {acc:.2f}%")

# -------------------- RUN --------------------
if __name__ == "__main__":
    train()