import os
import requests
import streamlit as st
from typing import TypedDict

from langchain_groq import ChatGroq
from langchain.agents import Tool
from langgraph.graph import StateGraph, END


# Real Tools


def basic_math_solver(expression: str) -> str:
    """Safely evaluate basic math expressions."""
    try:
        result = eval(expression, {"__builtins__": {}})
        return f"The result of '{expression}' is {result}"
    except Exception as e:
        return f"Error: invalid math expression ({e})"



def real_weather_tool(city: str) -> str:
    """Fetch concise real weather details using OpenWeatherMap API."""
    import os, requests

    WEATHER_API_KEY = "a7c36a2e3efea6bf6e71a9603bd144c0"
    if not city:
        return "⚠️ Please provide a city name (e.g., 'weather in Pune')."

    try:
        url = f"https://api.openweathermap.org/data/2.5/weather?q={city}&appid={WEATHER_API_KEY}"
        response = requests.get(url)

        if response.status_code == 200:
            data = response.json()

            # Extract key info
            city_name = data.get("name", city).title()
            country = data.get("sys", {}).get("country", "")
            temp_c = round(data["main"]["temp"] - 273.15, 1)
            weather_desc = data["weather"][0]["description"].capitalize()
            humidity = data["main"]["humidity"]

            link = f"https://openweathermap.org/city/{data.get('id', '')}"

            return (
                f"🌤 **Weather in {city_name}, {country}**\n\n"
                f"🌡 Temperature: {temp_c}°C\n"
                f"☁️ Condition: {weather_desc}\n"
                f"💧 Humidity: {humidity}%\n\n"
                f"🔗 [More details on OpenWeatherMap]({link})"
            )

        elif response.status_code == 404:
            return "❌ City not found. Please check the spelling."
        else:
            return f"⚠️ API Error {response.status_code}: {response.text}"

    except Exception as e:
        return f"⚠️ Error connecting to weather service: {e}"



def real_wikipedia_search(query: str) -> str:
    """Fetch summary info from Wikipedia using its API."""
    try:
        response = requests.get(
            "https://en.wikipedia.org/api/rest_v1/page/summary/" + query.replace(" ", "_")
        )
        if response.status_code == 200:
            data = response.json()
            title = data.get("title", "")
            extract = data.get("extract", "No summary found.")
            page_url = data.get("content_urls", {}).get("desktop", {}).get("page", "")
            return f"🧠 **{title}**\n\n{extract}\n\n🔗 [Read more on Wikipedia]({page_url})"
        else:
            return "❌ Could not fetch data from Wikipedia. Try another topic."
    except Exception as e:
        return f"⚠️ Error connecting to Wikipedia: {e}"



def english_to_hindi_translator(text: str) -> str:
    """Translate English text to Hindi using MyMemory API."""
    try:
        text_to_translate = (
            text.lower()
            .replace("translate", "")
            .replace("to hindi", "")
            .strip()
        )
        if not text_to_translate:
            return "Please enter text to translate. Example: 'Translate good morning to Hindi'."

        url = f"https://api.mymemory.translated.net/get?q={text_to_translate}&langpair=en|hi"
        response = requests.get(url)
        if response.status_code == 200:
            data = response.json()
            translated = data["responseData"]["translatedText"]
            link = "https://mymemory.translated.net/"
            return f"🈹 **English → Hindi Translation**\n\n**{text_to_translate}** → **{translated}**\n\n🔗 [Powered by MyMemory Translation API]({link})"
        else:
            return "❌ Could not fetch translation. Try again."
    except Exception as e:
        return f"⚠️ Error connecting to translation service: {e}"



#  Define LangGraph + Tool

tools = [
    Tool(name="MathSolver", func=basic_math_solver, description="Solve basic math expressions"),
    Tool(name="WeatherTool", func=real_weather_tool, description="Get real-time weather for a city"),
    Tool(name="WikiInfo", func=real_wikipedia_search, description="Get Wikipedia info about a topic"),
    Tool(name="Translator", func=english_to_hindi_translator, description="Translate English text to Hindi"),
]


class ChatState(TypedDict, total=False):
    user_input: str
    output: str


# LLM setup
GROQ_API_KEY = os.getenv("GROQ_API_KEY", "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")
llm = ChatGroq(model="llama-3.3-70b-versatile", api_key=GROQ_API_KEY)


# Chatbot node
def chatbot_node(state: ChatState) -> ChatState:
    user_text = state.get("user_input", "")
    user_lower = user_text.lower().strip()

    if any(w in user_lower for w in ["weather", "temperature", "rain"]):
        tokens = user_lower.split()
        city = tokens[-1] if tokens else ""
        return {"output": real_weather_tool(city)}

    elif any(op in user_lower for op in ["+", "-", "*", "/"]):
        return {"output": basic_math_solver(user_text)}

    elif "translate" in user_lower or "to hindi" in user_lower:
        return {"output": english_to_hindi_translator(user_text)}

    elif "who is" in user_lower or "what is" in user_lower:
        topic = user_lower.replace("who is", "").replace("what is", "").strip()
        return {"output": real_wikipedia_search(topic)}

    else:
        resp = llm.invoke(f"Answer the question: {user_text}")
        return {"output": resp.content}


# LangGraph
graph = StateGraph(ChatState)
graph.add_node("Chatbot", chatbot_node)
graph.set_entry_point("Chatbot")
graph.add_edge("Chatbot", END)
app_graph = graph.compile()


# ---------------------------
# 3️⃣ Streamlit Chat UI (Continuous Chat)
# ---------------------------

st.set_page_config(page_title="LangGraph Chatbot", page_icon="🤖")
st.title("🤖 LangGraph Multi-Tool Chatbot (Continuous Chat Mode)")

# Initialize session state
if "chat_history" not in st.session_state:
    st.session_state.chat_history = []

# Display previous messages
for chat in st.session_state.chat_history:
    with st.chat_message(chat["role"]):
        st.markdown(chat["content"])

# Input box
user_query = st.chat_input("Ask me something...")

if user_query:
    # Display user message
    st.session_state.chat_history.append({"role": "user", "content": user_query})
    with st.chat_message("user"):
        st.markdown(user_query)

    # Process response
    init_state: ChatState = {"user_input": user_query}
    result_state = app_graph.invoke(init_state)
    output = result_state.get("output", "")

    # Display bot message
    st.session_state.chat_history.append({"role": "assistant", "content": output})
    with st.chat_message("assistant"):
        st.markdown(output)
