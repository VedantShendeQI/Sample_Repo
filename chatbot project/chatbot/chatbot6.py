import os
import requests
import streamlit as st
from typing import TypedDict, Literal
import json
from langchain_groq import ChatGroq
from langchain_core.messages import HumanMessage, AIMessage, SystemMessage
from langgraph.graph import StateGraph, START, END
from IPython.display import display, Image

# --------------------------- TOOLS ---------------------------

def basic_math_solver(expression: str) -> str:
    """Safely evaluate basic math expressions."""
    try:
        result = eval(expression, {"__builtins__": {}})
        return f"The result of '{expression}' is {result}"
    except Exception as e:
        return f"Error: invalid math expression ({e})"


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


# Tool mapping
TOOLS_MAP = {
    "math": basic_math_solver,
    "weather": real_weather_tool,
    "wiki": real_wikipedia_search,
    "translate": english_to_hindi_translator
}

# ------------------------- LLM -----------------------------

GROQ_API_KEY = os.getenv(
    "GROQ_API_KEY",
    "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")

llm = ChatGroq(model="llama-3.3-70b-versatile", api_key=GROQ_API_KEY)

# ------------------- REACT AGENT GRAPH -----------------------

class ChatState(TypedDict):
    user_input: str
    thought: str
    action: str
    action_input: str
    observation: str
    iterations: int
    max_iterations: int
    final_answer: str
    output: str

def input_node(state: ChatState) -> ChatState:
    """Initialize the state"""
    return {
        "iterations": 0,
        "max_iterations": 3,
        "thought": "",
        "action": "",
        "action_input": "",
        "observation": "",
        "final_answer": ""
    }

def chatbot_node(state: ChatState) -> ChatState:
    """ReAct Agent: Reason and decide on action"""
    
    query = state["user_input"]
    iterations = state.get("iterations", 0)
    observation = state.get("observation", "")
    
    # Build context with previous observations
    context = f"User Query: {query}\n\n"
    if observation:
        context += f"Previous Observation: {observation}\n\n"
    
    system_prompt = """You are a ReAct (Reasoning + Acting) agent. Follow this pattern:

**Thought**: Reason about what to do next
**Action**: Choose one tool to use (math, weather, wiki, translate, or FINISH)
**Action Input**: The input for the tool

Available tools:
- math: For mathematical calculations
- weather: For weather information (provide city name)
- wiki: For Wikipedia searches (provide topic)
- translate: For English to Hindi translation (provide English text)
- FINISH: When you have the final answer

Return ONLY valid JSON:
{
    "thought": "your reasoning here",
    "action": "tool_name or FINISH",
    "action_input": "input for the tool",
    "final_answer": "only if action is FINISH, otherwise empty"
}

Examples:

Query: "What is 15 * 23?"
{
    "thought": "This is a math problem, I should use the math tool",
    "action": "math",
    "action_input": "15 * 23",
    "final_answer": ""
}

Query: "Tell me about Python programming"
{
    "thought": "This requires knowledge from Wikipedia",
    "action": "wiki",
    "action_input": "Python programming language",
    "final_answer": ""
}

After getting tool result:
{
    "thought": "I have the answer from the tool",
    "action": "FINISH",
    "action_input": "",
    "final_answer": "Present the tool result in a nice way"
}
"""
    
    messages = [
        SystemMessage(content=system_prompt),
        HumanMessage(content=context)
    ]
    
    response = llm.invoke(messages)
    raw_content = response.content
    
    try:
        decision = json.loads(raw_content)
        thought = decision.get("thought", "")
        action = decision.get("action", "FINISH")
        action_input = decision.get("action_input", "")
        final_answer = decision.get("final_answer", "")
    except Exception as e:
        # Fallback for general conversation
        thought = "No specific tool needed"
        action = "FINISH"
        action_input = ""
        final_answer = response.content
    
    return {
        "thought": thought,
        "action": action,
        "action_input": action_input,
        "final_answer": final_answer,
        "iterations": iterations + 1
    }

def tool_node(state: ChatState) -> ChatState:
    """Execute the selected tool and return observation"""
    action = state["action"]
    action_input = state["action_input"]
    
    if action in TOOLS_MAP:
        observation = TOOLS_MAP[action](action_input)
    else:
        observation = "Unknown tool"
    
    return {"observation": observation}

def should_continue(state: ChatState) -> Literal["chatbot", "output"]:
    """Decide whether to continue reasoning or finish"""
    action = state.get("action", "")
    iterations = state.get("iterations", 0)
    max_iterations = state.get("max_iterations", 3)
    
    # If FINISH action or max iterations reached, go to output
    if action == "FINISH" or iterations >= max_iterations:
        return "output"
    
    # If tool was used, go back to chatbot for next reasoning step
    if action in TOOLS_MAP:
        return "chatbot"
    
    return "output"

def output_node(state: ChatState) -> ChatState:
    """Generate final output"""
    final_answer = state.get("final_answer", "")
    observation = state.get("observation", "")
    
    # If we have a final answer from the agent
    if final_answer:
        output = final_answer
    # If we have an observation but no final answer (max iterations reached)
    elif observation:
        output = observation
    # Fallback: general conversation
    else:
        messages = [
            SystemMessage(content="You are a helpful AI assistant."),
            HumanMessage(content=state["user_input"])
        ]
        response = llm.invoke(messages)
        output = "🤖 " + response.content
    
    return {"output": output}

# ✅ Build ReAct graph: input -> chatbot <-> tool -> output
graph = StateGraph(ChatState)

# Add nodes
graph.add_node("input", input_node)
graph.add_node("chatbot", chatbot_node)
graph.add_node("tool", tool_node)
graph.add_node("output", output_node)

# Add edges
graph.add_edge(START, "input")
graph.add_edge("input", "chatbot")

# Conditional edge from chatbot: continue loop or finish
graph.add_conditional_edges(
    "chatbot",
    should_continue,
    {
        "chatbot": "chatbot",  # Loop back for another iteration
        "output": "output"      # Finish
    }
)

# Tool always goes back to chatbot for next reasoning step
graph.add_edge("tool", "chatbot")

# After chatbot decides, check if we need to use a tool
def route_after_chatbot(state: ChatState) -> Literal["tool", "output"]:
    """Route to tool if action is a tool, otherwise to output"""
    action = state.get("action", "FINISH")
    if action in TOOLS_MAP:
        return "tool"
    return "output"

# Update conditional edges to include tool routing
graph.add_conditional_edges(
    "chatbot",
    route_after_chatbot,
    {
        "tool": "tool",
        "output": "output"
    }
)

graph.add_edge("output", END)

app_graph = graph.compile()

# Visualizing the graph
script_dir = os.path.dirname(os.path.abspath(__file__))
image_path = os.path.join(script_dir, "graph_react.png")
try:
    with open(image_path, "wb") as f:
        f.write(app_graph.get_graph().draw_mermaid_png())
    display(Image(image_path))
except:
    pass

# -------------------- UI (Streamlit) ---------------------

st.set_page_config(page_title="LangGraph ReAct Agent", page_icon="🤖", layout="wide")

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

st.markdown("<div class='header'>✨ LangGraph ReAct Agent — Powered by Groq ⚡</div>", unsafe_allow_html=True)

col1, col2 = st.columns([1.2, 3])

with col1:
    st.markdown("### 🧠 Tools Available")
    st.markdown("- 🧮 Math Solver\n- 🌤 Weather Info\n- 🧠 Wikipedia Search\n- 🈹 Translator")
    st.markdown("#### ⚙️ Model:\nLLaMA 3.3-70B (Groq)")
    st.markdown("#### 🏗️ Architecture:\n**ReAct Agent Pattern**")
    st.markdown("#### 🔄 Process:\n**Thought → Action → Observation**")
    st.markdown("#### 👨‍💻 Developer:\n**Vedant Shende**")

with col2:
    st.markdown("## 💬 Chat with ReAct Agent\n---")

    if "chat_history" not in st.session_state: 
        st.session_state.chat_history = []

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
🚀 Built with ❤️ using <b>LangGraph ReAct Pattern</b>, <b>Groq</b>, and <b>Streamlit</b>  
© 2025 <b>Vedant Shende</b>
</div>
""", unsafe_allow_html=True)