import streamlit as st
from streamlit_drawable_canvas import st_canvas
import torch
import clip
from PIL import Image
import numpy as np

st.set_page_config(
    page_title="Sketch Recognizer",
    page_icon="🎨",
    layout="wide"
)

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

st.markdown('<div class="title">🎨 Sketch Recognizer</div>', unsafe_allow_html=True)
st.markdown('<div class="subtitle">描いた絵が何に似ているかをAIが判定します</div>', unsafe_allow_html=True)

with st.sidebar:
    st.header("⚙️ 設定")
    stroke_width = st.slider("ブラシの太さ", 1, 20, 5)
    stroke_color = st.color_picker("ブラシの色", "#000000")
    bg_color = st.color_picker("背景色", "#ffffff")
    st.divider()
    st.markdown("### 📋 使い方")
    st.markdown("1. キャンバスに絵を描く")
    st.markdown("2. 「判定する」ボタンを押す")
    st.markdown("3. AIが判定結果を表示")

candidates = [
    "a dog", "a cat", "a bird", "a fish", "a rabbit",
    "a car", "a bicycle", "a house", "a tree", "a flower",
    "a person", "a sun", "a star", "a heart", "an apple"
]

col1, col2 = st.columns([1, 1])

with col1:
    st.markdown("### ✏️ キャンバス")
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
    st.markdown("### 🔍 判定結果")
    
    if st.button("🚀 判定する", use_container_width=True):
        if canvas_result.image_data is not None:
            with st.spinner("AIが判定中..."):
                device = "cuda" if torch.cuda.is_available() else "cpu"
                model, preprocess = clip.load("ViT-B/32", device=device)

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
                    label = candidates[index].replace("a ", "").replace("an ", "")
                    score = value.item()
                    medal = ["🥇", "🥈", "🥉"][i]
                    st.markdown(f"""
                    <div class="result-card">
                        <div class="result-label">{medal} {label}</div>
                        <div class="result-score">{score:.0%} 一致</div>
                    </div>
                    """, unsafe_allow_html=True)
        else:
            st.warning("絵を描いてから判定してください")