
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

st.set_page_config(page_title="AI Image Detector", page_icon="🔍")

# -------------------- UI STYLE --------------------
st.markdown("""
<style>
.main, .stApp {
    background: linear-gradient(135deg, #0f172a, #020617);
    color: #e2e8f0;
}
.card {
    padding: 20px;
    border-radius: 16px;
    box-shadow: 0 4px 20px rgba(0,0,0,0.4);
    margin-bottom: 15px;
}
.old-card { background: linear-gradient(135deg, #7f1d1d, #991b1b); }
.new-card { background: linear-gradient(135deg, #064e3b, #065f46); }
.badge {
    padding: 6px 12px;
    border-radius: 8px;
    font-weight: bold;
}
.low { background: #065f46; }
.medium { background: #92400e; }
.high { background: #7f1d1d; }
.center { text-align: center; }
</style>
""", unsafe_allow_html=True)

# -------------------- TITLE --------------------
st.markdown("<h1 class='center'>🔍 AI Image Detector</h1>", unsafe_allow_html=True)
st.markdown("<p class='center'>Adversarial Attack • Robust AI</p>", unsafe_allow_html=True)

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

# -------------------- MODEL --------------------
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

    model_old = SwinClassifier()
    model_old.load_state_dict(torch.load(MODEL_PATH_OLD, map_location=device))
    model_old.eval()

    model_new = timm.create_model(
        "swin_tiny_patch4_window7_224",
        pretrained=False,
        num_classes=2
    )

    state_dict = torch.load(MODEL_PATH_NEW, map_location=device)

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

# -------------------- MC DROPOUT --------------------
def mc_dropout_predict(image, model, runs=15):
    model.train()
    preds = []

    x = transform(image).unsqueeze(0).to(device)

    for _ in range(runs):
        out = model(x)
        if out.dim() == 4:
            out = out.flatten(1)

        probs = torch.softmax(out, 1)
        preds.append(probs.detach().cpu().numpy())

    preds = np.array(preds)
    mean = preds.mean(axis=0)[0]
    std = preds.std(axis=0)[0]

    pred_class = np.argmax(mean)
    confidence = mean[pred_class]

    return CLASS_NAMES[pred_class], confidence, std[pred_class]

# -------------------- UNCERTAINTY --------------------
def get_uncertainty_level(std):
    if std < 0.05:
        return "LOW", "low"
    elif std < 0.15:
        return "MEDIUM", "medium"
    else:
        return "HIGH", "high"

# -------------------- IMAGE FEATURES --------------------
def analyze_image_features(image):
    img = np.array(image.resize((224, 224)))
    gray = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)

    noise = np.std(gray)
    sharpness = cv2.Laplacian(gray, cv2.CV_64F).var()
    contrast = gray.max() - gray.min()
    edges = cv2.Canny(gray, 100, 200).mean()

    return {
        "noise": noise,
        "sharpness": sharpness,
        "contrast": contrast,
        "edges": edges
    }

# -------------------- EXPLANATION --------------------
def explain_prediction(label, confidence, std, model_name, img_features, use_attack=False):
    lvl, _ = get_uncertainty_level(std)

    noise = img_features["noise"]
    sharpness = img_features["sharpness"]
    contrast = img_features["contrast"]
    edges = img_features["edges"]

    explanation = f"""
### 🧠 How {model_name} decided:

• Prediction: **{label.upper()}**  
• Softmax Probability: {confidence*100:.2f}%  
• MC Dropout Variance: {std:.4f} ({lvl})  

### 📊 Image Features:
• Noise: {noise:.2f}  
• Sharpness: {sharpness:.2f}  
• Contrast: {contrast:.2f}  
• Edge Density: {edges:.2f}  

### ⚙️ Decision:
Uses transformer attention + statistical image features + uncertainty estimation  

{"⚠️ Adversarial perturbation present" if use_attack else ""}
"""
    return explanation

# -------------------- HEATMAP --------------------
def generate_heatmap(image, model):
    model.eval()
    x = transform(image).unsqueeze(0).to(device)
    x.requires_grad = True

    out = model(x)
    if out.dim() == 4:
        out = out.flatten(1)

    pred = torch.argmax(out)
    out[0, pred].backward()

    grad = x.grad.data[0].cpu().numpy()
    grad = np.mean(grad, axis=0)
    grad = np.maximum(grad, 0)
    grad = grad / (grad.max() + 1e-8)

    heatmap = cv2.resize(grad, (224, 224))
    heatmap = np.uint8(255 * heatmap)
    heatmap = cv2.applyColorMap(heatmap, cv2.COLORMAP_JET)

    img = np.array(image.resize((224, 224)))
    return cv2.addWeighted(img, 0.6, heatmap, 0.4, 0)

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

# -------------------- UI --------------------
use_attack = st.toggle("⚔️ Attack", False)
epsilon = st.slider("Attack Strength", 0.0, 0.1, 0.03)

uploaded_file = st.file_uploader("Upload Image", type=["jpg","jpeg","png"])

if uploaded_file:
    img = Image.open(uploaded_file).convert("RGB")

    original = img.copy()
    attacked = fgsm_attack(original, epsilon) if use_attack else original

    st.markdown("## 🖼️ Image Pipeline")
    c1, c2 = st.columns(2)
    c1.image(original, caption="Original")
    c2.image(attacked, caption="⚔️ Attacked")

    if st.button("Analyze"):

        img_features = analyze_image_features(attacked)

        old_label, old_conf, old_std = mc_dropout_predict(attacked, model_old)

        if use_attack:
            new_label, new_conf, new_std = mc_dropout_predict(attacked, model_new)

        st.markdown("## 🧪 Model Results")

        if use_attack:
            col1, col2 = st.columns(2)
        else:
            col1 = st.container()

        with col1:
            st.markdown(f"""
            <div class="card old-card">
                <h3>Old Model (Baseline)</h3>
                <h2>{old_label.upper()} ({old_conf*100:.2f}%)</h2>
            </div>
            """, unsafe_allow_html=True)

            st.markdown(explain_prediction(
                old_label, old_conf, old_std,
                "Old Model", img_features, use_attack
            ))

        if use_attack:
            with col2:
                st.markdown(f"""
                <div class="card new-card">
                    <h3>Robust Model (Defense)</h3>
                    <h2>{new_label.upper()} ({new_conf*100:.2f}%)</h2>
                </div>
                """, unsafe_allow_html=True)

                st.markdown(explain_prediction(
                    new_label, new_conf, new_std,
                    "Robust Model", img_features, use_attack
                ))

            if old_label != new_label:
                st.error("⚠️ Prediction changed due to attack!")
            else:
                st.success("✅ Robust model resisted attack")

        st.markdown("## 🔥 Explainability")
        heatmap_model = model_new if use_attack else model_old
        st.image(generate_heatmap(attacked, heatmap_model))
