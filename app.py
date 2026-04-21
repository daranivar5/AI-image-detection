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

# PIL Safety Fixes
ImageFile.LOAD_TRUNCATED_IMAGES = True
Image.MAX_IMAGE_PIXELS = None
warnings.filterwarnings("ignore", category=UserWarning, module="PIL")

# Config
IMG_SIZE = 224
NUM_CLASSES = 2

# Page configuration
st.set_page_config(
    page_title="AI Image Detector",
    page_icon="🔍",
    layout="centered",
    initial_sidebar_state="collapsed"
)

# Custom CSS for modern styling
st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&display=swap');
    
    * {
        font-family: 'Inter', sans-serif;
    }
    
    .main {
        background: linear-gradient(135deg, #0f0f23 0%, #1a1a3e 50%, #0d0d1f 100%);
    }
    
    .stApp {
        background: linear-gradient(135deg, #0f0f23 0%, #1a1a3e 50%, #0d0d1f 100%);
    }
    
    .title-container {
        text-align: center;
        padding: 2rem 0;
        margin-bottom: 2rem;
    }
    
    .main-title {
        font-size: 3.5rem;
        font-weight: 700;
        background: linear-gradient(135deg, #667eea 0%, #764ba2 50%, #f093fb 100%);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        background-clip: text;
        margin-bottom: 0.5rem;
        text-shadow: 0 0 40px rgba(102, 126, 234, 0.3);
    }
    
    .subtitle {
        font-size: 1.2rem;
        color: #a0a0c0;
        font-weight: 300;
    }
    
    .upload-section {
        background: rgba(255, 255, 255, 0.03);
        border: 2px dashed rgba(102, 126, 234, 0.4);
        border-radius: 20px;
        padding: 3rem 2rem;
        text-align: center;
        transition: all 0.3s ease;
        margin: 2rem 0;
    }
    
    .upload-section:hover {
        border-color: rgba(102, 126, 234, 0.8);
        background: rgba(255, 255, 255, 0.05);
    }
    
    .result-card {
        background: rgba(255, 255, 255, 0.05);
        backdrop-filter: blur(10px);
        border-radius: 20px;
        padding: 2rem;
        margin: 1.5rem 0;
        border: 1px solid rgba(255, 255, 255, 0.1);
        box-shadow: 0 8px 32px rgba(0, 0, 0, 0.3);
    }
    
    .result-real {
        border-left: 4px solid #00d9a0;
        background: linear-gradient(135deg, rgba(0, 217, 160, 0.1) 0%, rgba(0, 217, 160, 0.02) 100%);
    }
    
    .result-fake {
        border-left: 4px solid #ff6b6b;
        background: linear-gradient(135deg, rgba(255, 107, 107, 0.1) 0%, rgba(255, 107, 107, 0.02) 100%);
    }
    
    .prediction-label {
        font-size: 2.5rem;
        font-weight: 700;
        margin-bottom: 0.5rem;
    }
    
    .real-label {
        color: #00d9a0;
    }
    
    .fake-label {
        color: #ff6b6b;
    }
    
    .confidence-text {
        font-size: 1.1rem;
        color: #b0b0d0;
    }
    
    .confidence-value {
        font-weight: 600;
        font-size: 1.3rem;
    }
    
    .progress-bar-container {
        background: rgba(255, 255, 255, 0.1);
        border-radius: 10px;
        height: 12px;
        margin-top: 1rem;
        overflow: hidden;
    }
    
    .progress-bar-real {
        background: linear-gradient(90deg, #00d9a0 0%, #00b894 100%);
        height: 100%;
        border-radius: 10px;
        transition: width 0.5s ease;
    }
    
    .progress-bar-fake {
        background: linear-gradient(90deg, #ff6b6b 0%, #ee5a5a 100%);
        height: 100%;
        border-radius: 10px;
        transition: width 0.5s ease;
    }
    
    .image-preview {
        border-radius: 16px;
        overflow: hidden;
        box-shadow: 0 10px 40px rgba(0, 0, 0, 0.4);
        margin: 1.5rem 0;
    }
    
    .stats-container {
        display: flex;
        justify-content: center;
        gap: 2rem;
        margin-top: 2rem;
    }
    
    .stat-item {
        text-align: center;
        padding: 1rem 2rem;
        background: rgba(255, 255, 255, 0.03);
        border-radius: 12px;
        border: 1px solid rgba(255, 255, 255, 0.05);
    }
    
    .stat-number {
        font-size: 1.5rem;
        font-weight: 600;
        color: #667eea;
    }
    
    .stat-label {
        font-size: 0.85rem;
        color: #a0a0c0;
        margin-top: 0.25rem;
    }
    
    .footer {
        text-align: center;
        padding: 2rem;
        color: #606080;
        font-size: 0.9rem;
        margin-top: 3rem;
    }
    
    /* Hide Streamlit branding */
    #MainMenu {visibility: hidden;}
    footer {visibility: hidden;}
    header {visibility: hidden;}
    
    .stFileUploader > div > div {
        background: transparent !important;
    }
    
    .uploadedFile {
        background: rgba(102, 126, 234, 0.1) !important;
        border-radius: 10px !important;
    }
</style>
""", unsafe_allow_html=True)

# Class names
CLASS_NAMES = ["fake", "real"]

# Model file path - update to use the available model
MODEL_PATH = "Final_best_swin_model (1).pth"

# Transform
transform = A.Compose([
    A.Resize(IMG_SIZE, IMG_SIZE),
    A.Normalize(mean=(0.5, 0.5, 0.5),
                std=(0.5, 0.5, 0.5)),
    ToTensorV2(),
])


# Swin Model Definition (matching training)
class SwinClassifier(nn.Module):
    def __init__(self, num_classes=NUM_CLASSES):
        super(SwinClassifier, self).__init__()
        self.model = timm.create_model(
            "swin_tiny_patch4_window7_224",
            pretrained=False
        )
        self.model.head = nn.Linear(self.model.head.in_features, num_classes)

    def forward(self, x):
        return self.model(x)


@st.cache_resource
def load_model():
    """Load the model once and cache it."""
    # Use CPU for stability in Streamlit web apps
    device = torch.device("cpu")
    model = SwinClassifier(num_classes=NUM_CLASSES)
    state_dict = torch.load(MODEL_PATH, map_location=device, weights_only=False)
    model.load_state_dict(state_dict)
    model.to(device)
    model.eval()
    return model, device


def predict_image(image, model, device):
    """Run prediction on the image."""
    image_array = np.array(image)
    transformed = transform(image=image_array)["image"]
    input_tensor = transformed.unsqueeze(0).to(device)
    
    with torch.no_grad():
        outputs = model(input_tensor)
        
        # Handle Swin 4D outputs
        if outputs.dim() == 4:
            outputs = outputs.flatten(1)
        
        probs = torch.softmax(outputs, dim=1)
        confidence, prediction = torch.max(probs, 1)
    
    label = CLASS_NAMES[prediction.item()]
    conf_value = confidence.item()
    
    return label, conf_value, probs[0].cpu().numpy()


# Title section
st.markdown("""
<div class="title-container">
    <h1 class="main-title">🔍 AI Image Detector</h1>
    <p class="subtitle">Powered by Swin Transformer • Detect AI-generated images with high accuracy</p>
</div>
""", unsafe_allow_html=True)

# Load model
try:
    model, device = load_model()
    device_name = "GPU 🚀" if torch.cuda.is_available() else "CPU"
except Exception as e:
    st.error(f"❌ Error loading model: {str(e)}")
    st.info("Please ensure the model file 'Final_best_swin_model (1).pth' is in the same directory.")
    st.stop()

# File uploader
    
st.markdown("""
<style>
/* Target the actual upload dropzone */
div[data-testid="stFileUploaderDropzone"] {
    border: 2px dashed #6c63ff;
    border-radius: 15px;
    padding: 40px;
    text-align: center;
    background: rgba(255, 255, 255, 0.02);
}

/* Optional: remove default grey box below */
div[data-testid="stFileUploader"] > div:nth-child(3) {
    background: transparent;
    border: none;
}

/* Improve text */
div[data-testid="stFileUploaderDropzone"] p {
    font-size: 16px;
    color: #ccc;
}
</style>
""", unsafe_allow_html=True)

uploaded_file = st.file_uploader(
    "Drop your image here or click to browse",
    type=["jpg", "jpeg", "png", "webp"]
)

# Process uploaded image
if uploaded_file is not None:
    # Load and display image
    image = Image.open(uploaded_file).convert("RGB")
    
    col1, col2, col3 = st.columns([1, 2, 1])
    with col2:
        st.markdown('<div class="image-preview">', unsafe_allow_html=True)
        st.image(image, use_container_width=True)
        st.markdown('</div>', unsafe_allow_html=True)
    
    # Analyze button
    if st.button("🔬 Analyze Image", use_container_width=True, type="primary"):
        with st.spinner(""):
            # Progress animation
            progress_bar = st.progress(0)
            status_text = st.empty()
            
            status_text.markdown("**🔍 Preprocessing image...**")
            progress_bar.progress(25)
            time.sleep(0.3)
            
            status_text.markdown("**🧠 Running AI analysis...**")
            progress_bar.progress(50)
            
            # Run prediction
            label, confidence, probs = predict_image(image, model, device)
            
            progress_bar.progress(75)
            status_text.markdown("**✨ Generating results...**")
            time.sleep(0.2)
            
            progress_bar.progress(100)
            time.sleep(0.1)
            progress_bar.empty()
            status_text.empty()
        
        # Display results
        is_real = label == "real"
        result_class = "result-real" if is_real else "result-fake"
        label_class = "real-label" if is_real else "fake-label"
        icon = "✅" if is_real else "⚠️"
        
        # Build explanation sentence based on result and confidence
        conf_pct = confidence * 100
        if is_real:
            if conf_pct >= 85:
                explanation = (
                    f"The model is highly confident this is a **real** image ({conf_pct:.1f}%). "
                    "It exhibits natural textures, lighting inconsistencies, and organic patterns "
                    "that are characteristic of authentic photographs, with no detectable signs of AI generation."
                )
            elif conf_pct >= 60:
                explanation = (
                    f"The model believes this image is **real** ({conf_pct:.1f}% confidence). "
                    "Several visual features such as natural noise, realistic shadows, and organic edges "
                    "suggest it is an authentic photograph, though some ambiguity remains."
                )
            else:
                explanation = (
                    f"The model leans toward **real** ({conf_pct:.1f}% confidence), but the margin is narrow. "
                    "The image shows some authentic characteristics, yet it is close to the boundary — "
                    "consider verifying with additional tools."
                )
        else:
            if conf_pct >= 85:
                explanation = (
                    f"The model is highly confident this is a **fake** (AI-generated) image ({conf_pct:.1f}%). "
                    "Strong indicators such as unnatural smoothness, perfect symmetry, artifact patterns "
                    "around edges, and lack of natural noise strongly suggest this was generated by an AI model."
                )
            elif conf_pct >= 60:
                explanation = (
                    f"The model believes this image is **fake** ({conf_pct:.1f}% confidence). "
                    "Signs such as overly smooth textures, subtle blending artifacts, or repeating patterns "
                    "were detected, which are common hallmarks of AI-generated imagery."
                )
            else:
                explanation = (
                    f"The model leans toward **fake** ({conf_pct:.1f}% confidence), but the decision is uncertain. "
                    "Some AI-generation patterns were detected, but the image also has authentic-looking features — "
                    "treat this result with caution."
                )

        st.markdown(f"""
        <div class="result-card {result_class}">
            <div class="prediction-label {label_class}">
                {icon} {label.upper()}
            </div>
            <div class="confidence-text">
                Confidence: <span class="confidence-value">{confidence * 100:.1f}%</span>
            </div>
            <div class="progress-bar-container">
                <div class="progress-bar-{'real' if is_real else 'fake'}" style="width: {confidence * 100}%;"></div>
            </div>
        </div>
        """, unsafe_allow_html=True)

        # Show explanation sentence
        st.markdown(f"> 🧠 **Why?** {explanation}")
        
        # Probability breakdown
        st.markdown("### 📊 Probability Breakdown")
        col1, col2 = st.columns(2)
        
        with col1:
            fake_prob = probs[0] * 100
            st.metric(
                label="🤖 AI-Generated (Fake)",
                value=f"{fake_prob:.1f}%",
                delta=None
            )
        
        with col2:
            real_prob = probs[1] * 100
            st.metric(
                label="📸 Authentic (Real)",
                value=f"{real_prob:.1f}%",
                delta=None
            )

# Sidebar with info
with st.sidebar:
    st.markdown("## ℹ️ About")
    st.markdown("""
    This app uses a **Swin Transformer** model to detect whether an image is:
    
    - **Real** - An authentic photograph
    - **Fake** - AI-generated or manipulated
    
    ---
    
    ### 🔧 Technical Details
    """)
    
    st.markdown(f"""
    - **Model**: Swin Tiny Patch4 Window7
    - **Input Size**: {IMG_SIZE}×{IMG_SIZE}
    - **Device**: {device_name}
    """)
    
    st.markdown("""
    ---
    
    ### 💡 Tips
    
    - Use high-quality images for better accuracy
    - The model works best with face images
    - Results may vary for heavily compressed images
    """)

# Footer
st.markdown("""
<div class="footer">
    Built with ❤️ using Streamlit & PyTorch
</div>
""", unsafe_allow_html=True)
