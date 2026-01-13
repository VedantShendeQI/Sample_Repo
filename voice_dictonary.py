"""
import speech_recognition as sr
import pyttsx3
from PyDictionary import PyDictionary
import streamlit as st

#Initialize
recognizer = sr.Recognizer()
engine = pyttsx3.init()
dictionary = PyDictionary()

#Function to speak
def speak(text):
    engine.say(text)
    engine.runAndWait()

#Streamlit UI
st.set_page_config(page_title="🎤 Voice Dictionary", page_icon="📚", layout="centered")
st.markdown("<h1 style='text-align: center; color: purple;'>🎤 Voice Dictionary Assistant 📚</h1>", unsafe_allow_html=True)

if st.button("🎙️ Speak a Word"):
    with sr.Microphone() as source:
        st.write("Listening... 🎧")
        audio = recognizer.listen(source)

    try:
        word = recognizer.recognize_google(audio)
        st.success(f"✅ You said: {word}")

        # Dictionary Lookup
        meaning = dictionary.meaning(word)
        synonyms = dictionary.synonym(word)
        antonyms = dictionary.antonym(word)

        # Show in UI
        st.subheader("📖 Meaning")
        st.write(meaning if meaning else "No meaning found.")

        st.subheader("🔄 Synonyms")
        st.write(synonyms if synonyms else "No synonyms found.")

        st.subheader("⛔ Antonyms")
        st.write(antonyms if antonyms else "No antonyms found.")

        # Voice Output
        if meaning:
            first_meaning = list(meaning.values())[0][0]
            speak(f"{word} means {first_meaning}")

    except Exception as e:
        st.error("❌ Sorry, could not recognize your voice.")
        speak("Sorry, I could not recognize your voice.")
"""
# voice_dictionary_app.py
import re
import io
import requests
import speech_recognition as sr
import pyttsx3
import streamlit as st
import nltk
from nltk.corpus import wordnet as wn
from gtts import gTTS

# First-time NLTK downloads (will be cached)
nltk.download('wordnet', quiet=True)
nltk.download('omw-1.4', quiet=True)

# Init
recognizer = sr.Recognizer()
engine = pyttsx3.init()

st.set_page_config(page_title="🎤 Voice Dictionary", page_icon="📚", layout="centered")
st.markdown(
    """
    <div style="background: linear-gradient(90deg,#8A2BE2,#FF6EC7); padding:20px; border-radius:10px">
      <h1 style="text-align:center; color:white; margin:0">🎤 Voice Dictionary Assistant</h1>
      <p style="text-align:center; color:#fff; margin:0">Say a word and get meaning, example, synonyms & antonyms</p>
    </div>
    """,
    unsafe_allow_html=True
)

def extract_word(raw_text: str) -> str:
    """Try to extract the main word from a spoken phrase.
       E.g. 'define serendipity' -> 'serendipity'"""
    if not raw_text:
        return ""
    # Keep only first chunk of letters (handles "define serendipity" -> "define")
    # Prefer last token if first contains 'define' or 'what is'
    text = raw_text.strip().lower()
    # Remove common lead words
    text = re.sub(r"^(define|what is|meaning of|tell me about)\s+", "", text)
    # pick the first contiguous alphabetic token (allow hyphen/apostrophe)
    m = re.search(r"[a-zA-Z'-]+", text)
    return m.group(0) if m else text

def lookup_dictionaryapi(word: str):
    """Query free dictionary API (dictionaryapi.dev). Returns None if not found."""
    try:
        url = f"https://api.dictionaryapi.dev/api/v2/entries/en/{word}"
        r = requests.get(url, timeout=5)
        if r.status_code != 200:
            return None
        data = r.json()
        meanings = []
        examples = []
        synonyms = set()
        antonyms = set()
        for entry in data:
            for meaning in entry.get("meanings", []):
                for d in meaning.get("definitions", []):
                    if d.get("definition"):
                        meanings.append(d.get("definition"))
                    if d.get("example"):
                        examples.append(d.get("example"))
                    for s in d.get("synonyms", []):
                        synonyms.add(s)
                    for a in d.get("antonyms", []):
                        antonyms.add(a)
        return {
            "meanings": meanings,
            "examples": examples,
            "synonyms": sorted(synonyms),
            "antonyms": sorted(antonyms),
        }
    except Exception:
        return None

def lookup_wordnet(word: str):
    synsets = wn.synsets(word)
    if not synsets:
        return None
    meanings = []
    examples = []
    synonyms = set()
    antonyms = set()
    for s in synsets:
        meanings.append(s.definition())
        examples.extend(s.examples())
        for lemma in s.lemmas():
            synonyms.add(lemma.name().replace('_', ' '))
            for ant in lemma.antonyms():
                antonyms.add(ant.name().replace('_', ' '))
    return {
        "meanings": meanings,
        "examples": examples,
        "synonyms": sorted(synonyms),
        "antonyms": sorted(antonyms),
    }

def speak_local(text: str):
    """Local TTS using pyttsx3 (works when running locally)"""
    try:
        engine.say(text)
        engine.runAndWait()
    except Exception as e:
        st.warning("Local TTS failed: " + str(e))

def speak_browser(text: str):
    """Create an mp3 with gTTS and send it to the browser via st.audio"""
    try:
        tts = gTTS(text)
        mp3_bytes = io.BytesIO()
        tts.write_to_fp(mp3_bytes)
        mp3_bytes.seek(0)
        st.audio(mp3_bytes.read(), format='audio/mp3')
    except Exception as e:
        st.warning("Browser TTS failed: " + str(e))
        # fallback to pyttsx3
        speak_local(text)

# UI controls
col1, col2 = st.columns(2)
with col1:
    btn_voice = st.button("🎙️ Speak a word (microphone)")
with col2:
    typed = st.text_input("Type a word here and press Enter")

st.markdown("---")

result_area = st.empty()

def present_results(word, source_name, res):
    result_area.markdown(f"### 🔎 Results for **{word}**  _(source: {source_name})_")
    if not res:
        result_area.warning("No definitions found.")
        return
    if res.get("meanings"):
        result_area.subheader("📖 Meaning")
        for i, m in enumerate(res["meanings"][:5], start=1):
            result_area.write(f"{i}. {m}")
    if res.get("examples"):
        result_area.subheader("💬 Example(s)")
        for ex in res["examples"][:3]:
            result_area.write(f"- {ex}")
    if res.get("synonyms"):
        result_area.subheader("🔄 Synonyms")
        result_area.write(", ".join(res["synonyms"][:20]))
    if res.get("antonyms"):
        result_area.subheader("⛔ Antonyms")
        result_area.write(", ".join(res["antonyms"][:20]))

def do_lookup(word):
    if not word:
        st.error("Please speak or type a word.")
        return
    st.info(f"Looking up: **{word}**")
    # Try dictionaryapi first
    res = lookup_dictionaryapi(word)
    source = "dictionaryapi.dev"
    if not res or not res.get("meanings"):
        # fallback to wordnet
        wn_res = lookup_wordnet(word)
        if wn_res:
            res = wn_res
            source = "wordnet (NLTK)"
    if not res:
        st.error("No results found from dictionary API or WordNet.")
        speak_browser(f"Sorry, I could not find definitions for {word}.")
        return
    present_results(word, source, res)

    # speak a short summary (first meaning + maybe example)
    speak_text = f"{word}. {res['meanings'][0] if res.get('meanings') else ''}"
    if res.get('examples'):
        speak_text += ". For example: " + res['examples'][0]
    # Play in browser (works for Streamlit client) and fallback to local TTS
    speak_browser(speak_text)

# When user types a word and presses Enter
if typed:
    clean = extract_word(typed)
    st.write("Raw typed:", repr(typed))
    do_lookup(clean)

# When user clicks the mic button
if btn_voice:
    try:
        with sr.Microphone() as source:
            st.write("Listening... (adjusting for ambient noise)")
            recognizer.adjust_for_ambient_noise(source, duration=0.6)
            audio = recognizer.listen(source, phrase_time_limit=5)
        raw = recognizer.recognize_google(audio)
        st.success("You said: " + raw)
        st.write("Raw recognized (repr):", repr(raw))
        word = extract_word(raw)
        st.write("Extracted word:", word)
        do_lookup(word)
    except sr.WaitTimeoutError:
        st.error("Listening timed out — try again.")
    except sr.UnknownValueError:
        st.error("Sorry, I couldn't understand what you said.")
    except sr.RequestError as e:
        st.error("Could not request results from Google Speech Recognition service; {0}".format(e))
    except Exception as e:
        st.error(f"Unexpected error: {e}")
