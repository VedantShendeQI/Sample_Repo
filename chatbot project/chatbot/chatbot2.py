import os
import requests
import streamlit as st
from typing import TypedDict, Literal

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


# ------------------------ LLM & AGENT -------------------------

GROQ_API_KEY = os.getenv(
    "GROQ_API_KEY",
    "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"
)

llm = ChatGroq(model="llama-3.3-70b-versatile", api_key=GROQ_API_KEY)

# Create agent with all tools for intelligent routing
agent = create_agent(
    model=llm,
    tools=[basic_math_solver, real_weather_tool, real_wikipedia_search, english_to_hindi_translator],
    system_prompt="You are a helpful chatbot. Analyze the user query and smartly select the appropriate tool to solve it. Use the tools provided to give accurate responses."
)


# ------------------- LANGGRAPH WORKFLOW -----------------------

class ChatState(TypedDict, total=False):
    user_input: str
    messages: list
    selected_tool: str
    tool_input: str
    tool_output: str
    output: str


def agent_router_node(state: ChatState) -> ChatState:
    """Agent node that decides which tool to use"""
    user_input = state["user_input"]
    
    # Invoke agent to analyze and decide which tool to use
    result = agent.invoke({"messages": [{"role": "user", "content": user_input}]})
    
    messages = result.get("messages", [])
    selected_tool = "direct_response"
    tool_input = ""
    
    # Extract tool call information from agent's decision
    for msg in messages:
        if hasattr(msg, "tool_calls") and msg.tool_calls:
            tool_call = msg.tool_calls[0]
            selected_tool = tool_call.get("name", "direct_response")
            tool_args = tool_call.get("args", {})
            
            # Extract input based on tool type
            if "expression" in tool_args:
                tool_input = tool_args["expression"]
            elif "city" in tool_args:
                tool_input = tool_args["city"]
            elif "query" in tool_args:
                tool_input = tool_args["query"]
            elif "text" in tool_args:
                tool_input = tool_args["text"]
            break
    
    return {
        "messages": messages,
        "selected_tool": selected_tool,
        "tool_input": tool_input
    }


def math_tool_node(state: ChatState) -> ChatState:
    """Node for math calculations"""
    tool_input = state.get("tool_input", "")
    result = basic_math_solver.invoke(tool_input)
    return {"tool_output": result}


def weather_tool_node(state: ChatState) -> ChatState:
    """Node for weather information"""
    tool_input = state.get("tool_input", "")
    result = real_weather_tool.invoke(tool_input)
    return {"tool_output": result}


def wikipedia_tool_node(state: ChatState) -> ChatState:
    """Node for Wikipedia search"""
    tool_input = state.get("tool_input", "")
    result = real_wikipedia_search.invoke(tool_input)
    return {"tool_output": result}


def translator_tool_node(state: ChatState) -> ChatState:
    """Node for translation"""
    tool_input = state.get("tool_input", "")
    result = english_to_hindi_translator.invoke(tool_input)
    return {"tool_output": result}


def direct_response_node(state: ChatState) -> ChatState:
    """Node for direct responses without tools"""
    user_input = state["user_input"]
    response = llm.invoke(f"Respond conversationally to: {user_input}")
    return {"tool_output": response.content}


def output_formatter_node(state: ChatState) -> ChatState:
    """Format the final output"""
    tool_output = state.get("tool_output", "No response generated")
    return {"output": tool_output}


def route_based_on_tool(state: ChatState) -> Literal["math_tool_node", "weather_tool_node", "wikipedia_tool_node", "translator_tool_node", "direct_response_node"]:
    """Route to appropriate tool node based on agent's decision"""
    selected_tool = state.get("selected_tool", "direct_response")
    
    routing_map = {
        "basic_math_solver": "math_tool_node",
        "real_weather_tool": "weather_tool_node",
        "real_wikipedia_search": "wikipedia_tool_node",
        "english_to_hindi_translator": "translator_tool_node"
    }
    
    return routing_map.get(selected_tool, "direct_response_node")


# Build the graph
graph = StateGraph(ChatState)

# Add nodes
graph.add_node("agent_router", agent_router_node)
graph.add_node("math_tool_node", math_tool_node)
graph.add_node("weather_tool_node", weather_tool_node)
graph.add_node("wikipedia_tool_node", wikipedia_tool_node)
graph.add_node("translator_tool_node", translator_tool_node)
graph.add_node("direct_response_node", direct_response_node)
graph.add_node("output_formatter", output_formatter_node)

# Add edges
graph.add_edge(START, "agent_router")

# Conditional routing from agent to tool nodes
graph.add_conditional_edges(
    "agent_router",
    route_based_on_tool,
    {
        "math_tool_node": "math_tool_node",
        "weather_tool_node": "weather_tool_node",
        "wikipedia_tool_node": "wikipedia_tool_node",
        "translator_tool_node": "translator_tool_node",
        "direct_response_node": "direct_response_node"
    }
)

# All tool nodes flow to output formatter
graph.add_edge("math_tool_node", "output_formatter")
graph.add_edge("weather_tool_node", "output_formatter")
graph.add_edge("wikipedia_tool_node", "output_formatter")
graph.add_edge("translator_tool_node", "output_formatter")
graph.add_edge("direct_response_node", "output_formatter")
graph.add_edge("output_formatter", END)

app_graph = graph.compile()



# --------------------------- UI SECTION ---------------------------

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
.user-msg { border-left: 4px solid #60a5fa; }
.bot-msg { border-left: 4px solid #4ade80; }
.tool-indicator {
    display: inline-block;
    padding: 0.25rem 0.6rem;
    border-radius: 12px;
    font-size: 0.7rem;
    font-weight: bold;
    margin-bottom: 0.5rem;
}
.math-tool { background: #fbbf24; color: #000; }
.weather-tool { background: #60a5fa; color: #000; }
.wiki-tool { background: #8b5cf6; color: #fff; }
.translate-tool { background: #22c55e; color: #000; }
</style>
""", unsafe_allow_html=True)

st.markdown("""
<div class='header'>
✨ LangGraph Smart Assistant — Multi-Node Workflow + create_agent Router ⚡
</div>
""", unsafe_allow_html=True)

col1, col2 = st.columns([1.2, 3])

with col1:
    st.markdown("### 🔧 Tool Nodes")
    st.markdown("- 🧮 **Math Tool Node**\n- 🌤 **Weather Tool Node**\n- 🧠 **Wikipedia Tool Node**\n- 🈹 **Translator Tool Node**")
    st.markdown("---")
    st.markdown("### 🔀 Workflow Steps")
    st.markdown("1. **Agent Router** (create_agent)\n2. **Conditional Routing**\n3. **Tool Execution Node**\n4. **Output Formatter**")
    st.markdown("---")
    st.markdown("#### ⚙️ Model:")
    st.markdown("LLaMA 3.3 - 70B (Groq)")
    st.markdown("#### 👨‍💻 Developer:")
    st.markdown("**Vedant Shende**")

with col2:
    st.markdown("## 💬 Chat with AI Assistant")
    st.markdown("---")

    if "chat_history" not in st.session_state:
        st.session_state.chat_history = []

    for chat in st.session_state.chat_history:
        role_class = "user-msg" if chat["role"] == "user" else "bot-msg"
        tool_used = chat.get("tool", "")
        
        tool_badge = ""
        if tool_used:
            tool_class_map = {
                "MATH": "math-tool",
                "WEATHER": "weather-tool",
                "WIKIPEDIA": "wiki-tool",
                "TRANSLATOR": "translate-tool"
            }
            tool_class = tool_class_map.get(tool_used, "")
            tool_badge = f"<span class='tool-indicator {tool_class}'>🔧 {tool_used}</span><br>"
        
        st.markdown(
            f"<div class='chat-message {role_class}'>{tool_badge}{chat['content']}</div>",
            unsafe_allow_html=True
        )

    user_query = st.chat_input("Type your message...")

    if user_query:
        st.session_state.chat_history.append({"role": "user", "content": user_query})
        
        # Invoke the graph
        result = app_graph.invoke({"user_input": user_query})
        
        output = result.get("output", "No response ❌")
        selected_tool = result.get("selected_tool", "")
        
        # Map tool names to display labels
        tool_display_names = {
            "basic_math_solver": "MATH",
            "real_weather_tool": "WEATHER",
            "real_wikipedia_search": "WIKIPEDIA",
            "english_to_hindi_translator": "TRANSLATOR"
        }
        
        tool_label = tool_display_names.get(selected_tool, "")
        
        st.session_state.chat_history.append({
            "role": "assistant",
            "content": output,
            "tool": tool_label
        })
        st.rerun()

st.markdown("---")
st.markdown("""
<div style='text-align: center; color: gray; font-size: 0.85rem; padding: 0.7rem; border-top: 1px solid #30363d; margin-top: 1rem;'>
🚀 Built with ❤️ using <b>LangGraph</b>, <b>Streamlit</b>, and <b>Groq</b> | © 2025 <b>Vedant Shende</b>
</div>
""", unsafe_allow_html=True)