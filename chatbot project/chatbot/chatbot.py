import os
import requests
import streamlit as st
from typing import TypedDict

from langchain_groq import ChatGroq
from langchain_core.tools import tool
from langgraph.prebuilt import create_react_agent
from langgraph.graph import StateGraph, START, END


# 1️⃣ Real Tools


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



# 2️⃣ LLM + Agent Setup 


GROQ_API_KEY = os.getenv(
    "GROQ_API_KEY",
    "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"
)

llm = ChatGroq(model="llama-3.3-70b-versatile", api_key=GROQ_API_KEY)

# ✅ Create the agent using LangGraph's create_react_agent
agent = create_react_agent(
    model=llm,
    tools=[basic_math_solver, real_weather_tool, real_wikipedia_search, english_to_hindi_translator],
    prompt="You are a helpful chatbot. Solve the query given by the user using the available tools and smartly select the appropriate tools for solving the query."
)

# 3️⃣ LangGraph State + Node


class ChatState(TypedDict, total=False):
    user_input: str
    output: str


def chatbot_node(state: ChatState) -> ChatState:
    """Agent-based chatbot node."""
    try:
        user_input = state["user_input"]
        
        # Invoke the agent with the new API format
        result = agent.invoke({
            "messages": [{"role": "user", "content": user_input}]
        })
        
        # Extract the output from the result
        if isinstance(result, dict) and "messages" in result:
            # Get the last message content
            messages = result["messages"]
            if messages:
                last_message = messages[-1]
                if hasattr(last_message, 'content'):
                    final_output = last_message.content
                elif isinstance(last_message, dict):
                    final_output = last_message.get("content", "No response.")
                else:
                    final_output = str(last_message)
            else:
                final_output = "No response."
        else:
            final_output = str(result)

        return {"output": final_output}
    except Exception as e:
        return {"output": f"⚠️ Error: {e}"}


graph = StateGraph(ChatState)
graph.add_node("Chatbot", chatbot_node)
graph.add_edge(START, "Chatbot")
graph.add_edge("Chatbot", END)
app_graph = graph.compile()


# 4️⃣ Streamlit UI


st.set_page_config(page_title="LangGraph AI Chatbot", page_icon="🤖", layout="wide")

st.markdown("""
    <style>
    body {
        background-color: #0b0f17;
        color: #e5e7eb;
        font-family: 'Poppins', sans-serif;
    }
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
    .chat-message {
        border: 1px solid #30363d;
        padding: 1rem;
        border-radius: 10px;
        margin-bottom: 0.8rem;
        background: #161b22;
    }
    .user-msg {
        border-left: 4px solid #60a5fa;
    }
    .bot-msg {
        border-left: 4px solid #4ade80;
    }
    </style>
""", unsafe_allow_html=True)


st.markdown("""
<div class='header'>
✨ LangGraph Smart Assistant — Powered by Groq + LangChain + Streamlit ⚡
</div>
""", unsafe_allow_html=True)

col1, col2 = st.columns([1.2, 3])

with col1:
    st.markdown("### 🧠 Tools Available")
    st.markdown("- 🧮 Math Solver\n- 🌤 Weather Info\n- 🧠 Wikipedia Search\n- 🈹 Translator")
    st.markdown("#### ⚙️ Model:\nLLaMA 3.3 - 70B (Groq)")
    st.markdown("#### 👨‍💻 Developer:\n**Vedant Shende**")

with col2:
    st.markdown("## 💬 Chat with AI Assistant")
    st.markdown("---")

    if "chat_history" not in st.session_state:
        st.session_state.chat_history = []

    for chat in st.session_state.chat_history:
        role_class = "user-msg" if chat["role"] == "user" else "bot-msg"
        st.markdown(f"<div class='chat-message {role_class}'>{chat['content']}</div>", unsafe_allow_html=True)

    user_query = st.chat_input("Type your message...")

    if user_query:
        st.session_state.chat_history.append({"role": "user", "content": user_query})
        result = app_graph.invoke({"user_input": user_query})
        output = result.get("output", "No response ❌")
        st.session_state.chat_history.append({"role": "assistant", "content": output})
        st.rerun()

st.markdown("---")
st.markdown(
    """
    <div style='
        text-align: center;
        color: gray;
        font-size: 0.85rem;
        padding: 0.7rem;
        border-top: 1px solid #30363d;
        margin-top: 1rem;
    '>
    🚀 Built with ❤️ using <b>LangGraph</b>, <b>Streamlit</b>, and <b>Groq</b> | © 2025 <b>Vedant Shende</b>
    </div>
    """,
    unsafe_allow_html=True
)