import streamlit as st
import torch
import torch.nn as nn
import numpy as np
from PIL import Image, ImageFile
import albumentations as A
from albumentations.pytorch import ToTensorV2
import timm
import time
import warnings
import cv2

# PIL Safety
ImageFile.LOAD_TRUNCATED_IMAGES = True
Image.MAX_IMAGE_PIXELS = None
warnings.filterwarnings("ignore", category=UserWarning, module="PIL")

IMG_SIZE = 224
NUM_CLASSES = 2

st.set_page_config(
    page_title="AI Image Detector",
    page_icon="🔍",
    layout="centered"
)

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

/* Upload box */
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

    # 1. Resize defense (VERY effective)
    img = cv2.resize(img, (200, 200))
    img = cv2.resize(img, (224, 224))

    # 2. Blur
    img = cv2.GaussianBlur(img, (5, 5), 0)

    # 3. Bit-depth reduction
    img = (img // 32) * 32

    return Image.fromarray(img)

# -------------------- ATTACK --------------------
def fgsm_attack(image, epsilon=0.03):
    img = np.array(image)
    transformed = transform(image=img)["image"]
    x = transformed.unsqueeze(0).to(device)
    x.requires_grad = True

    out = model(x)
    if out.dim()==4:
        out = out.flatten(1)

    _, pred = torch.max(out,1)
    loss = nn.CrossEntropyLoss()(out,pred)

    model.zero_grad()
    loss.backward()

    grad = x.grad.data
    perturbed = x + epsilon*grad.sign()
    perturbed = torch.clamp(perturbed,-1,1)

    perturbed = perturbed.squeeze().cpu().detach().numpy()
    perturbed = np.transpose(perturbed,(1,2,0))
    perturbed = ((perturbed*0.5+0.5)*255).astype(np.uint8)

    return Image.fromarray(perturbed)

# -------------------- PREDICT --------------------
def predict(image):
    arr = np.array(image)
    t = transform(image=arr)["image"]
    x = t.unsqueeze(0).to(device)

    with torch.no_grad():
        out = model(x)
        if out.dim()==4:
            out = out.flatten(1)
        probs = torch.softmax(out,1)
        conf, pred = torch.max(probs,1)

    return CLASS_NAMES[pred.item()], conf.item(), probs[0].cpu().numpy()

# -------------------- EXPLAINABILITY --------------------
def generate_integrated_gradients(model, image_tensor, target_class, steps=50):
    device = image_tensor.device
    # Black baseline in normalized space (mean=0.5, std=0.5)
    baseline = torch.full_like(image_tensor, -1.0)
    
    ig = torch.zeros_like(image_tensor)
    
    for i in range(1, steps + 1):
        alpha = i / steps
        scaled_input = baseline + alpha * (image_tensor - baseline)
        scaled_input.requires_grad_(True)
        
        out = model(scaled_input)
        if out.dim() == 4:
            out = out.flatten(1)
            
        score = out[:, target_class]
        model.zero_grad()
        score.backward()
        
        ig += scaled_input.grad.data
        
    ig = (ig / steps) * (image_tensor - baseline)
    return ig

def visualize_ig(ig_tensor, original_image):
    ig_np = ig_tensor.squeeze().cpu().detach().numpy()
    ig_sum = np.sum(np.abs(ig_np), axis=0) # [h, w] usually 224x224
    
    # Normalize
    ig_sum = (ig_sum - ig_sum.min()) / (ig_sum.max() - ig_sum.min() + 1e-8)
    
    orig_np = np.array(original_image)
    H, W = orig_np.shape[:2]
    
    # Resize IG map to original image size
    ig_sum_resized = cv2.resize(ig_sum, (W, H))
    
    # Apply colormap
    ig_cm = cv2.applyColorMap(np.uint8(255 * ig_sum_resized), cv2.COLORMAP_JET)
    ig_cm = cv2.cvtColor(ig_cm, cv2.COLOR_BGR2RGB)
    
    # Superimpose
    overlay = cv2.addWeighted(orig_np, 0.6, ig_cm, 0.4, 0)
    
    return Image.fromarray(overlay)

# -------------------- CONTROLS --------------------
st.markdown("### 🛠️ Settings")

c1,c2 = st.columns(2)
with c1:
    use_attack = st.toggle("⚔️ Attack", False)
with c2:
    use_defense = st.toggle("🛡️ Defense", True)

epsilon = st.slider("Attack Strength",0.0,0.1,0.03)

# -------------------- UPLOAD --------------------
uploaded_file = st.file_uploader(
    "Drop your image here or click to browse",
    type=["jpg","jpeg","png","webp"]
)

# -------------------- PROCESS --------------------
if uploaded_file:
    img = Image.open(uploaded_file).convert("RGB")

    original = img.copy()

    if use_attack:
        attacked = fgsm_attack(original, epsilon)
    else:
        attacked = original

    if use_defense:
        final = apply_defense(attacked)
    else:
        final = attacked

    # -------------------- DISPLAY --------------------
    st.markdown("### 🖼️ Comparison")
    col1,col2,col3 = st.columns(3)

    col1.image(original, caption="Original")
    col2.image(attacked, caption="⚔️ Attacked")
    col3.image(final, caption="🛡️ Final")

    # -------------------- PREDICTION --------------------
    if st.button("🔬 Analyze"):
        label, conf, probs = predict(final)

        st.success(f"{label.upper()} ({conf*100:.2f}%)")

        st.markdown("### 📊 Probabilities")
        st.write(f"Fake: {probs[0]*100:.2f}%")
        st.write(f"Real: {probs[1]*100:.2f}%")
        
        st.markdown("### 🔍 Explainability (Integrated Gradients)")
        with st.spinner("Generating explainability map..."):
            # Prepare tensor for IG
            arr = np.array(final)
            t = transform(image=arr)["image"]
            x = t.unsqueeze(0).to(device)
            target_class = 0 if label.lower() == "fake" else 1
            
            # Compute and visualize
            ig_tensor = generate_integrated_gradients(model, x, target_class)
            ig_img = visualize_ig(ig_tensor, final)
            
            # Display results
            ig_col1, ig_col2 = st.columns(2)
            ig_col1.image(final, caption="Analyzed Image", use_container_width=True)
            ig_col2.image(ig_img, caption="Integrated Gradients Overlay", use_container_width=True)