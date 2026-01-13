import os
import requests
import streamlit as st
from typing import TypedDict

from langchain_groq import ChatGroq
from langchain_core.tools import tool
from langchain.agents import create_agent
from langgraph.graph import StateGraph, START, END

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
    WEATHER_API_KEY = "a7c36a2e3efea6bf6e71a9603bd144c0"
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


# ------------------------- LLM -----------------------------

GROQ_API_KEY = os.getenv(
    "GROQ_API_KEY",
    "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"
)

llm = ChatGroq(model="llama-3.3-70b-versatile", api_key=GROQ_API_KEY)

agent = create_agent(
    model=llm,
    tools=[basic_math_solver, real_weather_tool, real_wikipedia_search, english_to_hindi_translator],
    system_prompt="You are a helpful chatbot. Decide which tool to use based on the user question."
)

# ------------------- ✅ MULTI-TOOL GRAPH PIPELINE -----------------------

class ChatState(TypedDict, total=False):
    user_input: str
    decision: str
    math_result: str
    weather_result: str
    wiki_result: str
    translate_result: str
    output: str


def input_node(state: ChatState) -> ChatState:
    return state


def agent_decision_node(state: ChatState) -> ChatState:
    query = state["user_input"]
    result = agent.invoke({"messages":[{"role":"user","content":query}]})
    msgs = result.get("messages", [])
    decision = msgs[-1].content if msgs else "No response"
    return {"decision": decision}


def math_node(state: ChatState) -> ChatState:
    q = state["user_input"]
    if any(c.isdigit() for c in q) and any(op in q for op in "+-*/"):
        return {"math_result": basic_math_solver.run(q)}
    return {"math_result": ""}


def weather_node(state: ChatState) -> ChatState:
    q = state["user_input"].lower()
    if "weather" in q or "temperature" in q:
        city = q.replace("weather", "").replace("temperature", "").strip()
        return {"weather_result": real_weather_tool.run(city)}
    return {"weather_result": ""}


def wiki_node(state: ChatState) -> ChatState:
    q = state["user_input"].lower()
    if "wiki" in q or "who is" in q or "what is" in q:
        topic = q.replace("wiki", "").strip()
        return {"wiki_result": real_wikipedia_search.run(topic)}
    return {"wiki_result": ""}


def translate_node(state: ChatState) -> ChatState:
    q = state["user_input"].lower()
    if "translate" in q or "hindi" in q:
        text = q.replace("translate", "").replace("to hindi","").replace("hindi","").strip()
        return {"translate_result": english_to_hindi_translator.run(text)}
    return {"translate_result": ""}


def output_node(state: ChatState) -> ChatState:
    for k in ["math_result","weather_result","wiki_result","translate_result"]:
        if state.get(k):
            return {"output": state[k]}
    return {"output": state["decision"]}


graph = StateGraph(ChatState)

graph.add_node("input", input_node)
graph.add_node("agent", agent_decision_node)
graph.add_node("math", math_node)
graph.add_node("weather", weather_node)
graph.add_node("wiki", wiki_node)
graph.add_node("translate", translate_node)
graph.add_node("output", output_node)

graph.add_edge(START, "input")
graph.add_edge("input", "agent")
graph.add_edge("agent", "math")
graph.add_edge("agent", "weather")
graph.add_edge("agent", "wiki")
graph.add_edge("agent", "translate")
graph.add_edge("math", "output")
graph.add_edge("weather", "output")
graph.add_edge("wiki", "output")
graph.add_edge("translate", "output")
graph.add_edge("output", END)

app_graph = graph.compile()

# --------------------------- UI SECTION ---------------------------

st.set_page_config(page_title="LangGraph AI Chatbot", page_icon="🤖", layout="wide")

st.markdown("""
<div class='header' style='background:linear-gradient(90deg,#3b82f6,#8b5cf6,#22c55e);
color:white;text-align:center;padding:1.2rem;border-radius:10px;font-size:1.5rem;font-weight:bold;margin-bottom:1.5rem;'>
✨ LangGraph Smart Assistant — Powered by Groq + LangChain + Streamlit ⚡
</div>
""", unsafe_allow_html=True)

col1, col2 = st.columns([1.2, 3])

with col1:
    st.markdown("### 🧠 Tools Available")
    st.markdown("- 🧮 Math Solver\n- 🌤 Weather Info\n- 🧠 Wikipedia Search\n- 🈹 Translator")

    st.markdown("#### ⚙️ Model:\nLLaMA 3.3-70B (Groq)")
    st.markdown("#### 👨‍💻 Developer:\n**Vedant Shende**")

with col2:
    st.markdown("## 💬 Chat with AI Assistant\n---")

    if "chat_history" not in st.session_state:
        st.session_state.chat_history = []

    for chat in st.session_state.chat_history:
        role_class = "user-msg" if chat["role"] == "user" else "bot-msg"
        st.markdown(f"<div class='chat-message {role_class}'>{chat['content']}</div>", unsafe_allow_html=True)

    query = st.chat_input("Type your message...")

    if query:
        st.session_state.chat_history.append({"role":"user","content":query})
        response = app_graph.invoke({"user_input":query})
        result = response.get("output","❌ No response")
        st.session_state.chat_history.append({"role":"assistant","content":result})
        st.rerun()

st.markdown("<hr><center>🚀 Built by <b>Vedant Shende</b></center>", unsafe_allow_html=True)
