"""
from transformers import pipeline
sentiment = pipeline("sentiment-analysis")
def detect_mood(text):
    result =  sentiment(text)[0]
    mood = result['label']
    if mood == 'POSITIVE':
        return "Happy"
    elif mood == 'NEGATIVE':
        return "Sad"
    else:
        return 'Neutral'



from deepface import DeepFace
import cv2

def detect_face_mood(image)
"""
# ----------------------------------------------------------
# 🎧 AI MOOD MUSIC PLAYER
# Detects your emotion using webcam and suggests Bollywood songs
# ----------------------------------------------------------

import streamlit as st
from deepface import DeepFace
import tempfile
import random
import webbrowser

# ------------------- SONG DATABASE -------------------
bollywood_songs = {
    "happy": [
        {"name": "Gallan Goodiyan – Dil Dhadakne Do", "url": "https://www.youtube.com/watch?v=qj3sEFW0fFo"},
        {"name": "Badtameez Dil – Yeh Jawaani Hai Deewani", "url": "https://www.youtube.com/watch?v=II2EO3Nw4m0"},
        {"name": "Kala Chashma – Baar Baar Dekho", "url": "https://www.youtube.com/watch?v=k4yXQkG2s1E"},
        {"name": "Kar Gayi Chull – Kapoor & Sons", "url": "https://www.youtube.com/watch?v=LsReWx9XdNs"},
        {"name": "Aankh Marey – Simmba", "url": "https://www.youtube.com/watch?v=_KhQT-LGb-4"}
    ],
    "sad": [
        {"name": "Channa Mereya – Ae Dil Hai Mushkil", "url": "https://www.youtube.com/watch?v=284Ov7ysmfA"},
        {"name": "Tujhe Kitna Chahne Lage – Kabir Singh", "url": "https://www.youtube.com/watch?v=6t-MjBazs3o"},
        {"name": "Agar Tum Saath Ho – Tamasha", "url": "https://www.youtube.com/watch?v=sK7riqg2mr4"},
        {"name": "Phir Le Aaya Dil – Barfi", "url": "https://www.youtube.com/watch?v=T4SimnaiktU"},
        {"name": "Tera Ban Jaunga – Kabir Singh", "url": "https://www.youtube.com/watch?v=EIxGOmQW3_s"}
    ],
    "neutral": [
        {"name": "Ilahi – Yeh Jawaani Hai Deewani", "url": "https://www.youtube.com/watch?v=SR6iYWJxHqs"},
        {"name": "Zinda – Bhaag Milkha Bhaag", "url": "https://www.youtube.com/watch?v=EGzfxVf2i_w"},
        {"name": "Yun Hi Chala Chal – Swades", "url": "https://www.youtube.com/watch?v=61-ZXc2SQbY"},
        {"name": "Safarnama – Tamasha", "url": "https://www.youtube.com/watch?v=VY1eFxgRR-k"},
        {"name": "Patakha Guddi – Highway", "url": "https://www.youtube.com/watch?v=-b3040Z6gaA"}
    ],
    "angry": [
        {"name": "Sadda Haq – Rockstar", "url": "https://www.youtube.com/watch?v=XT1nB7Z-Hx8"},
        {"name": "Zinda – Bhaag Milkha Bhaag", "url": "https://www.youtube.com/watch?v=EGzfxVf2i_w"},
        {"name": "Manzar Naya – Gully Boy", "url": "https://www.youtube.com/watch?v=kVxTrhojpFI"},
        {"name": "Apna Time Aayega – Gully Boy", "url": "https://www.youtube.com/watch?v=JfbXCWcozLQ"},
        {"name": "Lakshya Title Song – Lakshya", "url": "https://www.youtube.com/watch?v=Fq2CvmgoO7I"}
    ]
}

# ------------------- SONG RECOMMENDATION -------------------
def recommend_songs(mood):
    """
    Recommend multiple Bollywood songs based on detected mood.
    """
    mood = mood.lower()
    if mood in bollywood_songs:
        return random.sample(bollywood_songs[mood], min(4, len(bollywood_songs[mood])))
    else:
        return random.sample(bollywood_songs["neutral"], 4)


# ------------------- STREAMLIT APP UI -------------------
st.set_page_config(page_title="AI Mood Music Player", page_icon="🎧", layout="centered")

st.title("🎧 AI Mood Music Player")
st.markdown("### Detect your mood from live camera and play matching Bollywood songs!")
st.divider()

st.subheader("📸 Step 1: Capture Your Live Image")

# ------ Capture Image from Webcam ------
camera_image = st.camera_input("Take a photo using your webcam")

# ------ Emotion Detection ------
if camera_image is not None:
    with st.spinner("Analyzing your mood... 🧠"):
        # Save captured image temporarily
        with tempfile.NamedTemporaryFile(delete=False, suffix=".jpg") as temp_file:
            temp_file.write(camera_image.getbuffer())
            temp_path = temp_file.name

        try:
            # Analyze emotion using DeepFace
            analysis = DeepFace.analyze(img_path=temp_path, actions=['emotion'])
            mood = analysis[0]['dominant_emotion']

            st.success(f"### 😎 Your Detected Mood: {mood.capitalize()}")

            # Get recommended songs
            songs = recommend_songs(mood)

            st.markdown("### 🎵 Recommended Bollywood Songs for You:")
            song_names = [song['name'] for song in songs]

            # User selects one song
            selected_song = st.radio("Choose a song to play:", song_names)

            if st.button("▶ Play Selected Song"):
                # Find selected song URL and open it
                for song in songs:
                    if song['name'] == selected_song:
                        webbrowser.open(song['url'])
                        st.info(f"Playing: {song['name']}")
                        break

        except Exception as e:
            st.error(f"Error detecting mood: {e}")

else:
    st.info("Please capture your photo above to start mood detection.")

st.divider()
st.markdown("💡 *Tip:* Try smiling, frowning, or showing different expressions — see how your playlist changes!*")
