import os
import requests
import streamlit as st
from typing import TypedDict
import json
from langchain_groq import ChatGroq
from langchain_core.tools import tool
from langchain.agents import create_agent
from langgraph.graph import StateGraph, START, END
from  IPython.display import display,Image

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
    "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")

llm = ChatGroq(model="llama-3.3-70b-versatile", api_key=GROQ_API_KEY)


# ✅ Model will choose tool — not keywords
agent = create_agent(
    model=llm,
    tools=[basic_math_solver, real_weather_tool, real_wikipedia_search, english_to_hindi_translator],
    system_prompt="""
You are a tool selecting AI.

Your job: Look at user input and choose correct tool.

Return ONLY JSON like this:
{"tool": "math"} or {"tool":"weather"} or {"tool":"wiki"} or {"tool":"translate"} or {"tool":"none"}

Do NOT write anything else.
"""
)

# ------------------- GRAPH PIPELINE -----------------------

class ChatState(TypedDict, total=False):
    user_input: str
    decision: str
    math_result: str
    weather_result: str
    wiki_result: str
    translate_result: str
    output: str

def input_node(state: ChatState): 
    return state

# ✅ LLM returns tool name
def agent_decision_node(state: ChatState) -> ChatState:
    query = state["user_input"]
    result = agent.invoke({"messages":[{"role":"user","content":query}]})
    raw = result.get("messages", [])[-1].content

    try:
        decision = json.loads(raw).get("tool", "none")
    except:
        decision = "none"

    return {"decision": decision}

# ✅ Each node runs ONLY if model selected it
def math_node(state):
    if state["decision"] == "math":
        return {"math_result": basic_math_solver.run(state["user_input"])}
    return {"math_result": ""}

def weather_node(state):
    if state["decision"] == "weather":
        return {"weather_result": real_weather_tool.run(state["user_input"])}
    return {"weather_result": ""}

def wiki_node(state):
    if state["decision"] == "wiki":
        return {"wiki_result": real_wikipedia_search.run(state["user_input"])}
    return {"wiki_result": ""}

def translate_node(state):
    if state["decision"] == "translate":
        return {"translate_result": english_to_hindi_translator.run(state["user_input"])}
    return {"translate_result": ""}

def output_node(state):
    for k in ["math_result","weather_result","wiki_result","translate_result"]:
        if state.get(k): return {"output": state[k]}
    return {"output": "🤖 " + state["user_input"]}

# ✅ Graph stays same!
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

for tool in ["math","weather","wiki","translate"]:
    graph.add_edge(tool, "output")

graph.add_edge("output", END)

app_graph = graph.compile()


# Visualizing the graph
script_dir = os.path.dirname(os.path.abspath(__file__))
image_path = os.path.join(script_dir, "graph5.png")
with open(image_path, "wb") as f:
    f.write(app_graph.get_graph().draw_mermaid_png())
display(Image(image_path))

# -------------------- UI (Streamlit) ---------------------

st.set_page_config(page_title="LangGraph AI Chatbot", page_icon="🤖", layout="wide")

st.markdown("""
<style>
body {
    background-color: #0b0f17;
    color: #e5e7eb;
    font-family: 'Poppins', sans-serif;
}
.chat-message {
    border: 1px solid #30363d;
    padding: 1rem;
    border-radius: 10px;
    margin-bottom: 0.8rem;
    background: #161b22;
}
.user-msg { border-left: 4px solid #60a5fa; }
.bot-msg { border-left: 4px solid #4ade80; }
.header {
    background: linear-gradient(90deg, #3b82f6, #8b5cf6, #22c55e);
    color: white;
    text-align: center;
    padding: 1.2rem;
    border-radius: 10px;
    font-size: 1.5rem;
    font-weight: bold;
    margin-bottom: 1.5rem;
    box-shadow: 0 4px 12px rgba(0,0,0,0.3);
}
</style>
""", unsafe_allow_html=True)

st.markdown("<div class='header'>✨ LangGraph Smart Assistant — Powered by Groq ⚡</div>", unsafe_allow_html=True)

col1, col2 = st.columns([1.2, 3])

with col1:
    st.markdown("### 🧠 Tools Available")
    st.markdown("- 🧮 Math Solver\n- 🌤 Weather Info\n- 🧠 Wikipedia Search\n- 🈹 Translator")
    st.markdown("#### ⚙️ Model:\nLLaMA 3.3-70B (Groq)")
    st.markdown("#### 👨‍💻 Developer:\n**Vedant Shende**")

with col2:
    st.markdown("## 💬 Chat with AI Assistant\n---")

    if "chat_history" not in st.session_state: st.session_state.chat_history = []

    for msg in st.session_state.chat_history:
        role_html = "user-msg" if msg["role"]=="user" else "bot-msg"
        st.markdown(f"<div class='chat-message {role_html}'>{msg['content']}</div>", unsafe_allow_html=True)

    query = st.chat_input("Type your message...")

    if query:
        st.session_state.chat_history.append({"role":"user","content":query})
        response = app_graph.invoke({"user_input": query})
        st.session_state.chat_history.append({"role":"assistant","content": response.get('output','❌ No Reply')})
        st.rerun()

st.markdown("""
<hr>
<div style='text-align:center;color:gray;font-size:0.85rem;'>
🚀 Built with ❤️ using <b>LangGraph</b>, <b>Groq</b>, and <b>Streamlit</b>  
© 2025 <b>Vedant Shende</b>
</div>
""", unsafe_allow_html=True)
