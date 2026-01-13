import os
import streamlit as st
import speech_recognition as sr
from diffusers import StableDiffusionPipeline
import torch
from transformers import BertTokenizer , AutoModel

# 🧠 Ensure TensorFlow is disabled to prevent protobuf import issues
os.environ["USE_TF"] = "0"

# 🚀 Load Stable Diffusion Model (fast + accurate)
@st.cache_resource  # so model loads only once
def load_model():
    model_id = "stabilityai/sdxl-turbo"
    device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = torch.float16 if torch.cuda.is_available() else torch.float32

    pipe = StableDiffusionPipeline.from_pretrained(model_id, torch_dtype=dtype)
    pipe = pipe.to(device)
    return pipe


# 🖼️ Streamlit UI
st.set_page_config(page_title="Voice-to-Image AI Generator", page_icon="🎨")
st.title("🎨 Voice-to-Image AI Generator")
st.write("🎙️ Speak anything — AI will instantly create an image from your voice input!")

# Load model once
pipe = load_model()

# 🎤 Voice input button
if st.button("🎙️ Record Prompt"):
    recognizer = sr.Recognizer()
    with sr.Microphone() as source:
        st.info("🎧 Listening... Speak your image prompt clearly.")
        audio = recognizer.listen(source)
        st.success("✅ Voice captured! Processing...")

        try:
            # Convert voice → text
            prompt = recognizer.recognize_google(audio)
            st.write(f"🗣️ You said: **{prompt}**")

            # Generate image
            with st.spinner("🪄 Generating your image..."):
                image = pipe(prompt).images[0]
                st.image(image, caption=f"🎨 {prompt}", use_column_width=True)
                st.success("✅ Image generation complete!")

        except Exception as e:
            st.error(f"⚠️ Error: {e}")
