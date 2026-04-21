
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

# -------------------- UI --------------------
st.markdown("<h1 style='text-align:center;'>AI Image Detector</h1>", unsafe_allow_html=True)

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

# -------------------- LOAD --------------------
@st.cache_resource
def load_models():
    device = torch.device("cpu")

    model_old = SwinClassifier()
    model_old.load_state_dict(torch.load(MODEL_PATH_OLD, map_location=device))
    model_old.eval()

    model_new = timm.create_model("swin_tiny_patch4_window7_224", pretrained=False, num_classes=2)
    state_dict = torch.load(MODEL_PATH_NEW, map_location=device)

    fixed = {}
    for k, v in state_dict.items():
        if k == "head.weight":
            fixed["head.fc.weight"] = v
        elif k == "head.bias":
            fixed["head.fc.bias"] = v
        else:
            fixed[k] = v

    model_new.load_state_dict(fixed, strict=False)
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

# -------------------- IMAGE FEATURES --------------------
def analyze_image_features(image):
    img = np.array(image.resize((224, 224)))
    gray = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)

    return {
        "noise": np.std(gray),
        "sharpness": cv2.Laplacian(gray, cv2.CV_64F).var(),
        "contrast": gray.max() - gray.min(),
        "edges": cv2.Canny(gray, 100, 200).mean()
    }

# -------------------- EXPLANATION --------------------
def explain(label, conf, std, name, feat, attack):
    return f"""
{name} Decision

Prediction: {label.upper()}  
Confidence: {conf*100:.2f}%  
Uncertainty: {std:.4f}  

Noise: {feat['noise']:.2f}  
Sharpness: {feat['sharpness']:.2f}  
Contrast: {feat['contrast']:.2f}  
Edges: {feat['edges']:.2f}  

Method: Transformer + MC Dropout  
{"Adversarial input detected" if attack else ""}
"""

# -------------------- HEATMAP --------------------
def heatmap(image, model):
    x = transform(image).unsqueeze(0).to(device)
    x.requires_grad = True
    out = model(x)
    if out.dim()==4: out = out.flatten(1)
    pred = torch.argmax(out)
    out[0,pred].backward()

    grad = x.grad[0].cpu().numpy().mean(0)
    grad = np.maximum(grad,0)
    grad = grad/(grad.max()+1e-8)

    hm = cv2.resize(grad,(224,224))
    hm = np.uint8(255*hm)
    hm = cv2.applyColorMap(hm, cv2.COLORMAP_JET)

    img = np.array(image.resize((224,224)))
    return cv2.addWeighted(img,0.6,hm,0.4,0)

# -------------------- ATTACK --------------------
def fgsm(image, eps=0.03):
    x = transform(image).unsqueeze(0).to(device)
    x.requires_grad = True

    out = model_old(x)
    if out.dim()==4: out = out.flatten(1)
    _, pred = torch.max(out,1)

    loss = nn.CrossEntropyLoss()(out,pred)
    model_old.zero_grad()
    loss.backward()

    x = x + eps * x.grad.sign()
    x = torch.clamp(x,-1,1)

    x = x.squeeze().cpu().detach().numpy()
    x = np.transpose(x,(1,2,0))
    x = ((x*0.5+0.5)*255).astype(np.uint8)
    return Image.fromarray(x)

# -------------------- UI --------------------
use_attack = st.toggle("Attack")
eps = st.slider("Attack Strength",0.0,0.1,0.03)

file = st.file_uploader("Upload Image",["jpg","png","jpeg"])

if file:
    img = Image.open(file).convert("RGB")

    # ORIGINAL
    original = img.copy()

    # MODEL INPUT (224)
    model_input = img.resize((224,224))

    # ATTACK ON MODEL INPUT
    attacked_224 = fgsm(model_input,eps) if use_attack else model_input

    # UPSCALE FOR DISPLAY
    attacked_display = attacked_224.resize(original.size)

    st.markdown("## Image Pipeline")
    c1,c2 = st.columns(2)

    c1.image(original, caption="Original", use_container_width=True)
    c2.image(attacked_display, caption="Attacked", use_container_width=True)

    if st.button("Analyze"):

        feat = analyze_image_features(attacked_224)

        old_l, old_c, old_s = mc_dropout_predict(attacked_224,model_old)

        if use_attack:
            new_l, new_c, new_s = mc_dropout_predict(attacked_224,model_new)

        st.markdown("## Model Results")

        if use_attack:
            col1,col2 = st.columns(2)
        else:
            col1 = st.container()

        with col1:
            st.markdown(f"### Baseline Model\n**{old_l.upper()} ({old_c*100:.2f}%)**")
            st.markdown(explain(old_l,old_c,old_s,"Baseline Model",feat,use_attack))

        if use_attack:
            with col2:
                st.markdown(f"### Robust Model\n**{new_l.upper()} ({new_c*100:.2f}%)**")
                st.markdown(explain(new_l,new_c,new_s,"Robust Model",feat,use_attack))

            if old_l != new_l:
                st.error("Model misclassification under adversarial input")
            else:
                st.success("Robust model maintained prediction")

        st.markdown("## Explainability")
        st.image(heatmap(attacked_224, model_new if use_attack else model_old))
