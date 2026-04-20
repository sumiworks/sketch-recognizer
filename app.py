import streamlit as st
from streamlit_drawable_canvas import st_canvas
import torch
import clip
from PIL import Image
import numpy as np
import re

st.set_page_config(
    page_title="AI Sketch Recognizer",
    page_icon="🎨",
    layout="wide"
)

# Custom CSS for a professional look
st.markdown("""
<style>
    .stApp {
        background-color: #0e1117;
        color: #ffffff;
    }
    .title {
        font-size: 2.5rem;
        font-weight: bold;
        background: linear-gradient(90deg, #00d2ff, #7b2ff7);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        margin-bottom: 0.5rem;
    }
    .subtitle {
        color: #888888;
        font-size: 1rem;
        margin-bottom: 2rem;
    }
    .result-card {
        background-color: #1e2130;
        border-left: 4px solid #00d2ff;
        padding: 1rem;
        border-radius: 8px;
        margin: 0.5rem 0;
    }
    .result-label {
        font-size: 1.2rem;
        font-weight: bold;
        color: #00d2ff;
    }
    .result-score {
        font-size: 1rem;
        color: #ffffff;
    }
</style>
""", unsafe_allow_html=True)

st.markdown('<div class="title">🎨 AI Sketch Recognizer</div>', unsafe_allow_html=True)
st.markdown('<div class="subtitle">AI identifies what your sketch looks like using CLIP model.</div>', unsafe_allow_html=True)

@st.cache_resource
def load_clip_model():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model, preprocess = clip.load("ViT-B/32", device=device)
    return model, preprocess, device

model, preprocess, device = load_clip_model()

with st.sidebar:
    st.header("⚙️ Settings")
    stroke_width = st.slider("Brush Width", 1, 20, 5)
    stroke_color = st.color_picker("Brush Color", "#000000")
    bg_color = st.color_picker("Background Color", "#ffffff")
    st.divider()
    st.markdown("### 🏷️ Custom Labels")
    user_input = st.text_input("Add labels (comma separated)", placeholder="e.g. rocket, sushi")

default_candidates = [
    "dog", "cat", "bird", "fish", "rabbit",
    "car", "bicycle", "house", "tree", "flower",
    "person", "sun", "star", "heart", "apple"
]

custom_words = []
if user_input:
    raw_items = re.split(r'[ ,\./\s]+', user_input)
    custom_words = [x.strip().lower() for x in raw_items if x.strip()]

all_display_labels = sorted(list(set(default_candidates + custom_words)))

candidates = []
for word in all_display_labels:
    article = "an" if word[0] in "aeiou" else "a"
    candidates.append(f"{article} {word}")

with st.sidebar:
    if custom_words:
        st.caption("Current custom labels:")
        st.write(f"✅ {', '.join(custom_words)}")
    
    st.caption("The AI is looking for these objects:")
    st.write(", ".join(all_display_labels))
    st.divider()
    st.markdown("### 📋 How to use")
    st.markdown("1. Draw something on the canvas")
    st.markdown("2. Click the 'Recognize' button")
    st.markdown("3. See AI's top 3 predictions")

col1, col2 = st.columns([1, 1])

with col1:
    st.markdown("### ✏️ Canvas")
    canvas_result = st_canvas(
        fill_color="white",
        stroke_width=stroke_width,
        stroke_color=stroke_color,
        background_color=bg_color,
        width=400,
        height=400,
        drawing_mode="freedraw",
        key="canvas"
    )

with col2:
    st.markdown("### 🔍 Recognition Results")
    
    if st.button("🚀 Recognize", use_container_width=True):
        if canvas_result.image_data is not None:
            with st.spinner("AI is thinking..."):

                image = Image.fromarray(
                    canvas_result.image_data.astype(np.uint8)
                ).convert("RGB")

                image_input = preprocess(image).unsqueeze(0).to(device)
                text_input = clip.tokenize(candidates).to(device)

                with torch.no_grad():
                    image_features = model.encode_image(image_input)
                    text_features = model.encode_text(text_input)
                    similarity = (image_features @ text_features.T).softmax(dim=-1)

                values, indices = similarity[0].topk(3)

                for i, (value, index) in enumerate(zip(values, indices)):
                    label = candidates[index].replace("a ", "").replace("an ", "").capitalize()
                    score = value.item()
                    medal = ["🥇", "🥈", "🥉"][i]
                    st.markdown(f"""
                    <div class="result-card">
                        <div class="result-label">{medal} {label}</div>
                        <div class="result-score">{score:.0%} Match</div>
                    </div>
                    """, unsafe_allow_html=True)
        else:
            st.warning("Please draw something before recognizing.")