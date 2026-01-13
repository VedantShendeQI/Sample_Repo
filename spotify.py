# app.py
import streamlit as st
from openai import OpenAI

# Init LLM
API_KEY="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"
client = OpenAI(api_key=API_KEY)  # put your key here

# Example catalog (replace with your own or Jamendo/Archive URLs)
tracks = [
    {
        "id": "1",
        "title": "Acoustic Calm",
        "artist": "Creative Commons",
        "tags": ["calm", "acoustic", "study"],
        "url": "https://archive.org/download/testmp3testfile/mpthreetest.mp3"
    },
    {
        "id": "2",
        "title": "Upbeat Indie",
        "artist": "Free Beats",
        "tags": ["upbeat", "workout", "pop"],
        "url": "https://archive.org/download/sample-mp3-file/sample.mp3"
    },
    {
        "id": "3",
        "title": "Classical Piano",
        "artist": "Public Domain",
        "tags": ["classical", "piano", "relax"],
        "url": "https://archive.org/download/Mp3Sample_201502/mp3%20sample.mp3"
    }
]

st.title("🎵 Mini Spotify Clone (Demo)")

# User mood/prompt
prompt = st.text_input("What kind of music would you like? (e.g., calm, upbeat, classical)")

if st.button("Ask Agent"):
    # Build catalog text for the LLM
    catalog = "\n".join(
        [f"{t['id']} - {t['title']} ({t['tags']})" for t in tracks]
    )

    query = f"""
    You are a music assistant. 
    Given the user wants: {prompt}
    And the catalog:\n{catalog}\n
    Choose the best 1-2 tracks and return JSON: {{"picks": ["id1","id2"]}}
    """

    response = client.chat.completions.create(
        model="gpt-4o-mini",
        messages=[{"role":"user","content": query}],
        max_tokens=150,
        temperature=0.3
    )

    try:
        text = response.choices[0].message.content.strip()
        picks = eval(text)["picks"]  # safe because LLM returns JSON-like
        st.subheader("Agent Recommends:")
        for pid in picks:
            track = next((t for t in tracks if t["id"] == pid), None)
            if track:
                st.write(f"**{track['title']}** — {track['artist']}")
                st.audio(track["url"])
    except Exception as e:
        st.error(f"Agent output parse error: {e}")
