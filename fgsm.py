import streamlit as st
import torch
import torch.nn as nn
import numpy as np
from PIL import Image, ImageFile
import albumentations as A
from albumentations.pytorch import ToTensorV2
import timm
import warnings
import cv2

# -------------------- SAFETY --------------------
ImageFile.LOAD_TRUNCATED_IMAGES = True
Image.MAX_IMAGE_PIXELS = None
warnings.filterwarnings("ignore", category=UserWarning, module="PIL")

IMG_SIZE = 224
NUM_CLASSES = 2

st.set_page_config(page_title="AI Image Detector", page_icon="🔍", layout="centered")

# -------------------- CSS --------------------
st.markdown("""
<style>
.main, .stApp {
    background: linear-gradient(135deg, #0f0f23, #1a1a3e, #0d0d1f);
}
.main-title {
    text-align:center;
    font-size:3rem;
    font-weight:700;
    background: linear-gradient(135deg,#667eea,#764ba2,#f093fb);
    -webkit-background-clip:text;
    -webkit-text-fill-color:transparent;
}
.subtitle {
    text-align:center;
    color:#aaa;
    margin-bottom:2rem;
}
div[data-testid="stFileUploaderDropzone"] {
    border:2px dashed #6c63ff;
    border-radius:15px;
    padding:40px;
    text-align:center;
    background:rgba(255,255,255,0.02);
}
</style>
""", unsafe_allow_html=True)

# -------------------- TITLE --------------------
st.markdown('<div class="main-title">🔍 AI Image Detector</div>', unsafe_allow_html=True)
st.markdown('<div class="subtitle">Attack + Defense Demo (Research Level)</div>', unsafe_allow_html=True)

# -------------------- MODEL --------------------
CLASS_NAMES = ["fake", "real"]
MODEL_PATH = "Final_best_swin_model (1).pth"

transform = A.Compose([
    A.Resize(IMG_SIZE, IMG_SIZE),
    A.Normalize(mean=(0.5,0.5,0.5), std=(0.5,0.5,0.5)),
    ToTensorV2(),
])

class SwinClassifier(nn.Module):
    def __init__(self):
        super().__init__()
        self.model = timm.create_model("swin_tiny_patch4_window7_224", pretrained=False)
        self.model.head = nn.Linear(self.model.head.in_features, NUM_CLASSES)

    def forward(self,x):
        return self.model(x)

@st.cache_resource
def load_model():
    device = torch.device("cpu")
    model = SwinClassifier()
    model.load_state_dict(torch.load(MODEL_PATH, map_location=device))
    model.to(device)
    model.eval()
    return model, device

model, device = load_model()

# -------------------- DEFENSE --------------------
def apply_defense(image):
    img = np.array(image)
    img = cv2.resize(img, (200, 200))
    img = cv2.resize(img, (224, 224))
    img = cv2.GaussianBlur(img, (5, 5), 0)
    img = (img // 32) * 32
    return Image.fromarray(img)

# -------------------- ATTACK --------------------
def fgsm_attack(image, epsilon=0.03):
    img = np.array(image)
    t = transform(image=img)["image"]
    x = t.unsqueeze(0).to(device)
    x.requires_grad = True

    out = model(x)
    if out.dim() == 4:
        out = out.flatten(1)

    _, pred = torch.max(out, 1)
    loss = nn.CrossEntropyLoss()(out, pred)

    model.zero_grad()
    loss.backward()

    grad = x.grad.data
    perturbed = x + epsilon * grad.sign()
    perturbed = torch.clamp(perturbed, -1, 1)

    perturbed = perturbed.squeeze().cpu().detach().numpy()
    perturbed = np.transpose(perturbed, (1, 2, 0))
    perturbed = ((perturbed * 0.5 + 0.5) * 255).astype(np.uint8)

    return Image.fromarray(perturbed)

# -------------------- PREDICT --------------------
def predict(image):
    arr = np.array(image)
    t = transform(image=arr)["image"]
    x = t.unsqueeze(0).to(device)

    with torch.no_grad():
        out = model(x)
        if out.dim() == 4:
            out = out.flatten(1)
        probs = torch.softmax(out, 1)
        conf, pred = torch.max(probs, 1)

    return CLASS_NAMES[pred.item()], conf.item(), probs[0].cpu().numpy()

# -------------------- EXPLAINABILITY --------------------
def generate_integrated_gradients(model, image_tensor, target_class, steps=50):
    baseline = torch.full_like(image_tensor, -1.0)
    ig = torch.zeros_like(image_tensor)

    for i in range(1, steps + 1):
        alpha = i / steps
        scaled = baseline + alpha * (image_tensor - baseline)
        scaled.requires_grad_(True)

        out = model(scaled)
        if out.dim() == 4:
            out = out.flatten(1)

        score = out[:, target_class]
        model.zero_grad()
        score.backward()

        ig += scaled.grad.data

    ig = (ig / steps) * (image_tensor - baseline)
    return ig

def visualize_ig(ig_tensor, original_image):
    ig_np = ig_tensor.squeeze().cpu().detach().numpy()
    ig_sum = np.sum(np.abs(ig_np), axis=0)
    ig_sum = (ig_sum - ig_sum.min()) / (ig_sum.max() - ig_sum.min() + 1e-8)

    orig_np = np.array(original_image)
    H, W = orig_np.shape[:2]
    ig_sum = cv2.resize(ig_sum, (W, H))

    heatmap = cv2.applyColorMap(np.uint8(255 * ig_sum), cv2.COLORMAP_JET)
    heatmap = cv2.cvtColor(heatmap, cv2.COLOR_BGR2RGB)

    overlay = cv2.addWeighted(orig_np, 0.6, heatmap, 0.4, 0)
    return Image.fromarray(overlay)

# -------------------- CONTROLS --------------------
st.markdown("### 🛠️ Settings")
c1, c2 = st.columns(2)

with c1:
    use_attack = st.toggle("⚔️ Attack", False)
with c2:
    use_defense = st.toggle("🛡️ Defense", True)

epsilon = st.slider("Attack Strength", 0.0, 0.1, 0.03)

# -------------------- UPLOAD --------------------
uploaded_file = st.file_uploader(
    "Drop your image here or click to browse",
    type=["jpg","jpeg","png","webp"]
)

# -------------------- PROCESS --------------------
if uploaded_file:
    img = Image.open(uploaded_file).convert("RGB")

    original = img.copy()
    attacked = fgsm_attack(original, epsilon) if use_attack else original
    final = apply_defense(attacked) if use_defense else attacked

    # Images
    st.markdown("### 🖼️ Comparison")
    c1, c2, c3 = st.columns(3)
    c1.image(original, caption="Original")
    c2.image(attacked, caption="⚔️ Attacked")
    c3.image(final, caption="🛡️ Final")

    # -------------------- ANALYZE --------------------
    if st.button("🔬 Analyze"):

        # Predictions
        label_orig, conf_orig, _ = predict(original)
        label_att, conf_att, _ = predict(attacked)
        label_final, conf_final, probs = predict(final)

        # -------------------- COMPARISON --------------------
        st.markdown("### 🧪 Prediction Comparison")

        col1, col2, col3 = st.columns(3)

        col1.success(f"🟢 Original\n\n{label_orig.upper()} ({conf_orig*100:.1f}%)")

        if label_att != label_orig:
            col2.error(f"⚔️ Attack\n\n{label_att.upper()} ({conf_att*100:.1f}%)")
        else:
            col2.warning(f"⚔️ Attack\n\n{label_att.upper()} ({conf_att*100:.1f}%)")

        if label_final == label_orig:
            col3.success(f"🛡️ Defense\n\n{label_final.upper()} ({conf_final*100:.1f}%)")
        else:
            col3.warning(f"🛡️ Defense\n\n{label_final.upper()} ({conf_final*100:.1f}%)")

        # -------------------- INSIGHT --------------------
        st.markdown("### 🧠 Insight")

        if label_orig != label_att:
            if label_final == label_orig:
                st.success("✅ Defense successfully recovered prediction")
            else:
                st.warning("⚠️ Defense partially effective but not perfect")
        else:
            st.info("ℹ️ Attack had minimal impact")

        # -------------------- FINAL RESULT --------------------
        st.markdown("### 🎯 Final Prediction")
        st.success(f"{label_final.upper()} ({conf_final*100:.2f}%)")

        # -------------------- PROB --------------------
        st.markdown("### 📊 Probabilities")
        st.write(f"Fake: {probs[0]*100:.2f}%")
        st.write(f"Real: {probs[1]*100:.2f}%")

        # -------------------- EXPLAINABILITY --------------------
        st.markdown("### 🔍 Explainability")
        with st.spinner("Generating IG..."):
            arr = np.array(final)
            t = transform(image=arr)["image"]
            x = t.unsqueeze(0).to(device)

            target = 0 if label_final == "fake" else 1
            ig = generate_integrated_gradients(model, x, target)
            ig_img = visualize_ig(ig, final)

            c1, c2 = st.columns(2)
            c1.image(final, caption="Input")
            c2.image(ig_img, caption="IG Heatmap")