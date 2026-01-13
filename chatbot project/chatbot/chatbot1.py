import os
import requests
import streamlit as st
from typing import TypedDict

from langchain_groq import ChatGroq
from langchain_core.tools import tool
from langchain.agents import create_agent
from langgraph.graph import StateGraph, START, END

# ---------------------------
# STREAMLIT SECRETS (ONLY CHANGE)
# ---------------------------

GROQ_API_KEY = st.secrets["GROQ_API_KEY"]
WEATHER_API_KEY = st.secrets["WEATHER_API_KEY"]

# --------------------------- TOOLS ---------------------------

@tool
def basic_math_solver(expression: str) -> str:
    """Safely evaluate basic math expressions."""
    try:
        result = eval(expression, {"__builtins__": {}})
        return f"The result of '{expression}' is {result}"
    except Exception as e:
        return f"Error: invalid math expression ({e})"


@tool
def real_weather_tool(city: str) -> str:
    """Fetch real-time weather info for a city."""
    if not city:
        return "⚠️ Please provide a city name."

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

            return (
                f"🌤 **Weather in {city_name}, {country}**\n\n"
                f"🌡 Temperature: {temp_c}°C\n"
                f"☁️ Condition: {weather_desc}\n"
                f"💧 Humidity: {humidity}%"
            )

        elif response.status_code == 404:
            return "❌ City not found."
        else:
            return f"⚠️ API Error {response.status_code}"

    except Exception as e:
        return f"⚠️ Error: {e}"


@tool
def real_wikipedia_search(query: str) -> str:
    """Get short Wikipedia summary of a topic."""
    try:
        headers = {"User-Agent": "LangGraph-Chatbot/1.0 (VedantShende)"}
        query = query.strip().replace(" ", "_")
        url = f"https://en.wikipedia.org/api/rest_v1/page/summary/{query}"
        response = requests.get(url, headers=headers)

        if response.status_code == 200:
            data = response.json()
            title = data.get("title", "")
            extract = data.get("extract", "")
            if not extract:
                return "No summary found for this topic."
            return f"🧠 **{title}**\n\n{extract}"

        elif response.status_code == 404:
            return "Topic not found on Wikipedia."
        else:
            return f"⚠️ Wikipedia API Error: {response.status_code}"

    except Exception as e:
        return f"⚠️ Error: {e}"


@tool
def english_to_hindi_translator(text: str) -> str:
    """Translate English text to Hindi."""
    try:
        url = f"https://api.mymemory.translated.net/get?q={text}&langpair=en|hi"
        response = requests.get(url)

        if response.status_code == 200:
            data = response.json()
            translated = data["responseData"]["translatedText"]
            return f"🈹 **English → Hindi**\n\n{text} → **{translated}**"
        else:
            return "Could not fetch translation."

    except Exception as e:
        return f"⚠️ Error: {e}"


# ------------------------ LLM & AGENT -------------------------

llm = ChatGroq(
    model="llama-3.3-70b-versatile",
    api_key=GROQ_API_KEY
)

agent = create_agent(
    model=llm,
    tools=[
        basic_math_solver,
        real_weather_tool,
        real_wikipedia_search,
        english_to_hindi_translator
    ],
    system_prompt=(
        "You are a helpful chatbot. "
        "Solve the user query using the available tools "
        "and smartly select the appropriate tool."
    )
)

# ------------------------ LANGGRAPH ---------------------------

class ChatState(TypedDict, total=False):
    user_input: str
    output: str


def chatbot_node(state: ChatState) -> ChatState:
    user_input = state["user_input"]

    result = agent.invoke(
        {"messages": [{"role": "user", "content": user_input}]}
    )

    messages = result.get("messages", [])
    if messages:
        last_message = messages[-1]
        final_output = getattr(
            last_message,
            "content",
            last_message.get("content", "No response")
        )
    else:
        final_output = "No response"

    return {"output": final_output}


graph = StateGraph(ChatState)
graph.add_node("chatbot", chatbot_node)
graph.add_edge(START, "chatbot")
graph.add_edge("chatbot", END)
app_graph = graph.compile()

# --------------------------- UI -------------------------------

st.set_page_config(
    page_title="LangGraph AI Chatbot",
    page_icon="🤖",
    layout="wide"
)

st.markdown("""
<div style="
    background: linear-gradient(90deg,#3b82f6,#8b5cf6,#22c55e);
    color:white;
    text-align:center;
    padding:1.2rem;
    border-radius:10px;
    font-size:1.5rem;
    font-weight:bold;
">
✨ LangGraph Smart Assistant — Powered by Groq + LangChain + Streamlit ⚡
</div>
""", unsafe_allow_html=True)

if "chat_history" not in st.session_state:
    st.session_state.chat_history = []

for chat in st.session_state.chat_history:
    st.markdown(f"**{chat['role'].capitalize()}:** {chat['content']}")

user_query = st.chat_input("Type your message...")

if user_query:
    st.session_state.chat_history.append(
        {"role": "user", "content": user_query}
    )
    result = app_graph.invoke({"user_input": user_query})
    output = result.get("output", "No response ❌")
    st.session_state.chat_history.append(
        {"role": "assistant", "content": output}
    )
    st.rerun()
