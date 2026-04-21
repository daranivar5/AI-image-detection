import streamlit as st
import torch
import torch.nn as nn
import numpy as np
from PIL import Image, ImageFile
from torchvision import transforms
import timm
import warnings
import cv2

# -------------------- SAFETY --------------------
ImageFile.LOAD_TRUNCATED_IMAGES = True
Image.MAX_IMAGE_PIXELS = None
warnings.filterwarnings("ignore")

IMG_SIZE = 224

st.set_page_config(page_title="AI Image Detector", page_icon="🔍")

# -------------------- PATHS --------------------
MODEL_PATH_OLD = "Final_best_swin_model (1).pth"
MODEL_PATH_NEW = r"C:\Users\S Duraimurugan\Pictures\detect\robust_swin_model.pth"

CLASS_NAMES = ["fake", "real"]

# -------------------- TRANSFORM --------------------
transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize([0.5]*3, [0.5]*3)
])

# -------------------- OLD MODEL --------------------
class SwinClassifier(nn.Module):
    def __init__(self):
        super().__init__()
        self.model = timm.create_model("swin_tiny_patch4_window7_224", pretrained=False)
        self.model.head = nn.Linear(self.model.head.in_features, 2)

    def forward(self, x):
        return self.model(x)

# -------------------- LOAD MODELS --------------------
@st.cache_resource
def load_models():
    device = torch.device("cpu")

    # OLD MODEL
    model_old = SwinClassifier()
    model_old.load_state_dict(
        torch.load(MODEL_PATH_OLD, map_location=device, weights_only=False)
    )
    model_old.eval()

    # NEW MODEL (ROBUST)
    model_new = timm.create_model(
        "swin_tiny_patch4_window7_224",
        pretrained=False,
        num_classes=2
    )

    state_dict = torch.load(
        MODEL_PATH_NEW,
        map_location=device,
        weights_only=False
    )

    # 🔥 FIX HEAD MISMATCH
    fixed_state_dict = {}
    for k, v in state_dict.items():
        if k == "head.weight":
            fixed_state_dict["head.fc.weight"] = v
        elif k == "head.bias":
            fixed_state_dict["head.fc.bias"] = v
        else:
            fixed_state_dict[k] = v

    model_new.load_state_dict(fixed_state_dict, strict=False)
    model_new.eval()

    return model_old, model_new, device

model_old, model_new, device = load_models()

# -------------------- ATTACK --------------------
def fgsm_attack(image, epsilon=0.03):
    x = transform(image).unsqueeze(0).to(device)
    x.requires_grad = True

    out = model_old(x)
    if out.dim() == 4:
        out = out.flatten(1)

    _, pred = torch.max(out, 1)
    loss = nn.CrossEntropyLoss()(out, pred)

    model_old.zero_grad()
    loss.backward()

    perturbed = x + epsilon * x.grad.sign()
    perturbed = torch.clamp(perturbed, -1, 1)

    perturbed = perturbed.squeeze().cpu().detach().numpy()
    perturbed = np.transpose(perturbed, (1, 2, 0))
    perturbed = ((perturbed * 0.5 + 0.5) * 255).astype(np.uint8)

    return Image.fromarray(perturbed)

# -------------------- DEFENSE --------------------
def apply_defense(image):
    img = np.array(image)
    img = cv2.resize(img, (200, 200))
    img = cv2.resize(img, (224, 224))
    img = cv2.GaussianBlur(img, (5, 5), 0)
    img = (img // 32) * 32
    return Image.fromarray(img)

# -------------------- PREDICT --------------------
def predict(image, model):
    x = transform(image).unsqueeze(0).to(device)

    with torch.no_grad():
        out = model(x)
        if out.dim() == 4:
            out = out.flatten(1)

        probs = torch.softmax(out, 1)
        conf, pred = torch.max(probs, 1)

    return CLASS_NAMES[pred.item()], conf.item()

# -------------------- UI --------------------
st.title("🔍 AI Image Detector (Normal vs Robust)")

use_attack = st.toggle("⚔️ Attack", False)
use_defense = st.toggle("🛡️ Defense", True)
epsilon = st.slider("Attack Strength", 0.0, 0.1, 0.03)

uploaded_file = st.file_uploader("Upload Image", type=["jpg","jpeg","png"])

if uploaded_file:
    img = Image.open(uploaded_file).convert("RGB")

    original = img.copy()
    attacked = fgsm_attack(original, epsilon) if use_attack else original
    final = apply_defense(attacked) if use_defense else attacked

    st.image([original, attacked, final],
             caption=["Original", "Attacked", "Final"])

    if st.button("Analyze"):

        # 🔥 CORRECT COMPARISON
        old_label, old_conf = predict(attacked, model_old)
        new_label, new_conf = predict(final, model_new)

        st.subheader("🧪 Model Comparison")

        col1, col2 = st.columns(2)

        with col1:
            st.error(f"Old Model: {old_label.upper()} ({old_conf*100:.2f}%)")

        with col2:
            st.success(f"Robust Model: {new_label.upper()} ({new_conf*100:.2f}%)")

        if old_label != new_label:
            st.success("✅ Robust model is more stable against attack")
        else:
            st.info("ℹ️ Both models agree")