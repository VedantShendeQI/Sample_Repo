import speech_recognition as sr
import pyttsx3


recognizer = sr.Recognizer()
engine = pyttsx3.init()


#function to make python speak
def speak(text):
    engine.say(text)
    engine.runAndWait()


#use microphone as the source
with sr.Microphone() as source:
    print("🎤 Say something...")
    audio = recognizer.listen(source)
try:
    text = recognizer.recognize_google(audio)
    print("📝 You said:", text)
    #python replies
    reply =f"You said{text}.Nice!"
    speak(reply)
except sr.UnknownValueError:
    print("❌ Could not understand audio")
except sr.RequestError:
    print("⚠️ Could not request results (check internet)")