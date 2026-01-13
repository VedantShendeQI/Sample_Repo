import os
import requests
import streamlit as st
from typing import TypedDict

from langchain_groq import ChatGroq
from langgraph.graph import StateGraph, END
from langgraph.prebuilt import create_agent
from langchain.tools import tool
from langchain_core.pydantic import BaseModel



# ---------------------------
# 1️⃣ Real Tools
# ---------------------------

def basic_math_solver(expression: str) -> str:
    """Safely evaluate basic math expressions."""
    try:
        result = eval(expression, {"__builtins__": {}})
        return f"The result of '{expression}' is {result}"
    except Exception as e:
        return f"Error: invalid math expression ({e})"


def real_weather_tool(city: str) -> str:
    """Fetch concise real weather details using OpenWeatherMap API."""
    WEATHER_API_KEY = "a7c36a2e3efea6bf6e71a9603bd144c0"
    if not city:
        return "⚠️ Please provide a city name (e.g., 'weather in Pune')."

    try:
        url = f"https://api.openweathermap.org/data/2.5/weather?q={city}&appid={WEATHER_API_KEY}"
        response = requests.get(url)

        if response.status_code == 200:
            data = response.json()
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
            return "❌ City not found."
        else:
            return f"⚠️ API Error {response.status_code}"
    except Exception as e:
        return f"⚠️ Error: {e}"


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
            return "❌ Could not fetch data from Wikipedia."
    except Exception as e:
        return f"⚠️ Error: {e}"


def english_to_hindi_translator(text: str) -> str:
    """Translate English text to Hindi using MyMemory API."""
    try:
        url = f"https://api.mymemory.translated.net/get?q={text}&langpair=en|hi"
        response = requests.get(url)
        if response.status_code == 200:
            data = response.json()
            translated = data["responseData"]["translatedText"]
            return f"🈹 **English → Hindi**\n\n{text} → **{translated}**"
        else:
            return "❌ Could not fetch translation."
    except Exception as e:
        return f"⚠️ Error: {e}"


# ---------------------------
# 2️⃣ Define Tools
# ---------------------------

tools = [
    Tool(name="MathSolver", func=basic_math_solver, description="Solve basic math expressions."),
    Tool(name="WeatherTool", func=real_weather_tool, description="Get real-time weather info for a city."),
    Tool(name="WikiInfo", func=real_wikipedia_search, description="Get short Wikipedia summary of a topic."),
    Tool(name="Translator", func=english_to_hindi_translator, description="Translate English text to Hindi."),
]

# ---------------------------
# 3️⃣ LLM + Agent Setup
# ---------------------------

GROQ_API_KEY = os.getenv("GROQ_API_KEY", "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")
llm = ChatGroq(model="llama-3.3-70b-versatile", api_key=GROQ_API_KEY)

# Create an agent that can automatically decide which tool to use
agent = initialize_agent(
    tools=tools,
    llm=llm,
    agent_type="zero-shot-react-description",  # LLM decides tool based on user query
    verbose=True
)


# ---------------------------
# 4️⃣ LangGraph Setup
# ---------------------------

class ChatState(TypedDict, total=False):
    user_input: str
    output: str


def chatbot_node(state: ChatState) -> ChatState:
    """The chatbot node lets the agent decide which tool to use."""
    user_input = state["user_input"]
    response = agent.run(user_input)
    return {"output": response}


graph = StateGraph(ChatState)
graph.add_node("Chatbot", chatbot_node)
graph.set_entry_point("Chatbot")
graph.add_edge("Chatbot", END)
app_graph = graph.compile()


# ---------------------------
# 5️⃣ Streamlit UI
# ---------------------------

st.set_page_config(page_title="LangGraph Chatbot", page_icon="🤖")
st.title("🤖 LangGraph AI Agent Chatbot (Auto Tool Selection)")

if "chat_history" not in st.session_state:
    st.session_state.chat_history = []

# Display chat history
for chat in st.session_state.chat_history:
    with st.chat_message(chat["role"]):
        st.markdown(chat["content"])

# User input
user_query = st.chat_input("Ask me anything...")

if user_query:
    st.session_state.chat_history.append({"role": "user", "content": user_query})
    with st.chat_message("user"):
        st.markdown(user_query)

    init_state = {"user_input": user_query}
    result = app_graph.invoke(init_state)
    output = result.get("output", "No response")

    st.session_state.chat_history.append({"role": "assistant", "content": output})
    with st.chat_message("assistant"):
        st.markdown(output)
