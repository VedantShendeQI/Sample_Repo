import os
import requests
import streamlit as st
from typing import TypedDict, Annotated, Literal
from typing_extensions import TypedDict
from langchain_groq import ChatGroq
from langchain_core.messages import HumanMessage, AIMessage, SystemMessage, ToolMessage
from langgraph.graph import StateGraph, START, END
from langgraph.graph.message import add_messages
from langgraph.prebuilt import ToolNode
from IPython.display import display, Image

# ========================= TOOL DEFINITIONS =========================

def basic_math_solver(expression: str) -> str:
    """
    Safely evaluate basic math expressions.
    
    Args:
        expression: A mathematical expression to evaluate (e.g., "2+2", "15*23")
    
    Returns:
        The result of the calculation
    """
    try:
        result = eval(expression, {"__builtins__": {}})
        return f"The result of '{expression}' is {result}"
    except Exception as e:
        return f"Error: invalid math expression ({e})"


def get_weather(city: str) -> str:
    """
    Fetch real-time weather information for a city.
    
    Args:
        city: Name of the city to get weather for
    
    Returns:
        Weather information including temperature, condition, and humidity
    """
    WEATHER_API_KEY = "a7c36a2e3efea6bf6e71a9603bd144c0"
    
    if not city:
        return "⚠️ Please provide a city name."

    try:
        url = f"https://api.openweathermap.org/data/2.5/weather?q={city}&appid={WEATHER_API_KEY}"
        response = requests.get(url, timeout=5)
        
        if response.status_code == 200:
            data = response.json()
            city_name = data.get("name", city).title()
            country = data.get("sys", {}).get("country", "")
            temp_c = round(data["main"]["temp"] - 273.15, 1)
            weather_desc = data["weather"][0]["description"].capitalize()
            humidity = data["main"]["humidity"]
            return (
                f"🌤 Weather in {city_name}, {country}:\n"
                f"Temperature: {temp_c}°C\n"
                f"Condition: {weather_desc}\n"
                f"Humidity: {humidity}%"
            )
        elif response.status_code == 404:
            return f"❌ City '{city}' not found. Please check the spelling."
        else:
            return f"⚠️ Weather API Error: {response.status_code}"
    except Exception as e:
        return f"⚠️ Error fetching weather: {str(e)}"


def search_wikipedia(query: str) -> str:
    """
    Get a summary from Wikipedia about a topic.
    
    Args:
        query: The topic to search for on Wikipedia
    
    Returns:
        A summary of the Wikipedia article
    """
    try:
        headers = {"User-Agent": "LangGraph-Chatbot/1.0"}
        query_formatted = query.strip().replace(" ", "_")
        url = f"https://en.wikipedia.org/api/rest_v1/page/summary/{query_formatted}"
        response = requests.get(url, headers=headers, timeout=5)
        
        if response.status_code == 200:
            data = response.json()
            title = data.get("title", "")
            extract = data.get("extract", "")
            
            if not extract:
                return "No summary found for this topic."
            
            return f"📚 {title}\n\n{extract}"
        elif response.status_code == 404:
            return f"❌ Topic '{query}' not found on Wikipedia."
        else:
            return f"⚠️ Wikipedia API Error: {response.status_code}"
    except Exception as e:
        return f"⚠️ Error searching Wikipedia: {str(e)}"


def translate_to_hindi(text: str) -> str:
    """
    Translate English text to Hindi.
    
    Args:
        text: English text to translate
    
    Returns:
        Hindi translation of the input text
    """
    try:
        url = f"https://api.mymemory.translated.net/get?q={text}&langpair=en|hi"
        response = requests.get(url, timeout=5)
        
        if response.status_code == 200:
            data = response.json()
            translated = data["responseData"]["translatedText"]
            return f"🈹 Translation: {translated}"
        else:
            return "⚠️ Could not fetch translation."
    except Exception as e:
        return f"⚠️ Error translating: {str(e)}"


# Convert functions to LangChain tools with proper schemas
from langchain_core.tools import tool

@tool
def math_calculator(expression: str) -> str:
    """Calculate the result of a mathematical expression like '2+2' or '15*23'."""
    return basic_math_solver(expression)

@tool
def weather_checker(city: str) -> str:
    """Get current weather information for a specific city."""
    return get_weather(city)

@tool
def wikipedia_searcher(query: str) -> str:
    """Search Wikipedia for information about a topic."""
    return search_wikipedia(query)

@tool
def hindi_translator(text: str) -> str:
    """Translate English text to Hindi."""
    return translate_to_hindi(text)


# List of all available tools
tools = [math_calculator, weather_checker, wikipedia_searcher, hindi_translator]

# ========================= LLM SETUP =========================

GROQ_API_KEY = os.getenv(
    "GROQ_API_KEY",
    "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"
)

# Bind tools to LLM - this allows the LLM to call tools
llm = ChatGroq(
    model="llama-3.3-70b-versatile",
    api_key=GROQ_API_KEY,
    temperature=0
)
llm_with_tools = llm.bind_tools(tools)

# ========================= STATE DEFINITION =========================

class AgentState(TypedDict):
    """State of the agent workflow."""
    messages: Annotated[list, add_messages]
    # add_messages automatically handles message list updates


# ========================= GRAPH NODES =========================

def input_node(state: AgentState) -> AgentState:
    """
    Input node: Receives user input and initializes the conversation.
    Simply passes through the state.
    """
    return state


def chatbot_node(state: AgentState) -> AgentState:
    """
    Chatbot node: The LLM processes messages and decides whether to:
    1. Call a tool (if needed)
    2. Respond directly (if no tool needed)
    
    The LLM automatically formats tool calls using the bound tools.
    """
    messages = state["messages"]
    
    # Add system message at the start if not present
    if not any(isinstance(m, SystemMessage) for m in messages):
        system_msg = SystemMessage(content="""You are a helpful AI assistant with access to these tools:

1. **math_calculator**: For mathematical calculations
2. **weather_checker**: For weather information about cities
3. **wikipedia_searcher**: For searching Wikipedia
4. **hindi_translator**: For translating English to Hindi

When a user asks a question:
- If it requires a tool, call the appropriate tool
- If it's general conversation, respond naturally
- Be concise and helpful
- Always confirm what you're doing before using a tool""")
        messages = [system_msg] + messages
    
    # Invoke LLM with tool binding
    response = llm_with_tools.invoke(messages)
    
    return {"messages": [response]}


def should_continue(state: AgentState) -> Literal["tools", "output"]:
    """
    Conditional edge: Determines whether to call tools or finish.
    
    Checks the last message:
    - If it contains tool_calls, route to tools node
    - Otherwise, route to output node
    """
    messages = state["messages"]
    last_message = messages[-1]
    
    # If the LLM makes a tool call, route to tools
    if hasattr(last_message, "tool_calls") and last_message.tool_calls:
        return "tools"
    
    # Otherwise, finish
    return "output"


def output_node(state: AgentState) -> AgentState:
    """
    Output node: Prepares the final response for the user.
    Extracts the content from the last AI message.
    """
    return state


# ========================= BUILD GRAPH =========================

# Initialize the graph
workflow = StateGraph(AgentState)

# Add nodes
workflow.add_node("input", input_node)
workflow.add_node("chatbot", chatbot_node)

# ToolNode automatically handles tool execution
tool_node = ToolNode(tools)
workflow.add_node("tools", tool_node)

workflow.add_node("output", output_node)

# Define the flow
workflow.add_edge(START, "input")
workflow.add_edge("input", "chatbot")

# Conditional edge: chatbot decides to use tools or finish
workflow.add_conditional_edges(
    "chatbot",
    should_continue,
    {
        "tools": "tools",
        "output": "output"
    }
)

# After tools execute, go back to chatbot to process results
workflow.add_edge("tools", "chatbot")

# Output is the end
workflow.add_edge("output", END)

# Compile the graph
app = workflow.compile()

# Visualize the graph
try:
    script_dir = os.path.dirname(os.path.abspath(__file__))
    image_path = os.path.join(script_dir, "workflow_graph.png")
    with open(image_path, "wb") as f:
        f.write(app.get_graph().draw_mermaid_png())
    display(Image(image_path))
except:
    pass

# ========================= STREAMLIT UI =========================

st.set_page_config(
    page_title="LangGraph AI Assistant",
    page_icon="🤖",
    layout="wide",
    initial_sidebar_state="expanded"
)

st.markdown("""
<style>
    .stApp {
        background-color: #0e1117;
    }
    .chat-message {
        padding: 1.5rem;
        border-radius: 0.8rem;
        margin-bottom: 1rem;
        border: 1px solid #262730;
        animation: fadeIn 0.3s ease-in;
    }
    @keyframes fadeIn {
        from { opacity: 0; transform: translateY(10px); }
        to { opacity: 1; transform: translateY(0); }
    }
    .user-message {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        border-left: 4px solid #667eea;
    }
    .assistant-message {
        background: linear-gradient(135deg, #1e3a8a 0%, #1e40af 100%);
        border-left: 4px solid #3b82f6;
    }
    .tool-message {
        background: linear-gradient(135deg, #065f46 0%, #059669 100%);
        border-left: 4px solid #10b981;
        font-size: 0.9rem;
    }
    .header-gradient {
        background: linear-gradient(90deg, #667eea 0%, #764ba2 50%, #f093fb 100%);
        padding: 2rem;
        border-radius: 1rem;
        text-align: center;
        margin-bottom: 2rem;
        box-shadow: 0 8px 32px rgba(102, 126, 234, 0.3);
    }
    .stChatInput {
        border-radius: 2rem;
    }
</style>
""", unsafe_allow_html=True)

# Header
st.markdown("""
<div class='header-gradient'>
    <h1 style='color: white; margin: 0;'>🤖 LangGraph AI Assistant</h1>
    <p style='color: #f0f0f0; margin: 0.5rem 0 0 0;'>Powered by Groq LLaMA 3.3 • Built with LangGraph</p>
</div>
""", unsafe_allow_html=True)

# Sidebar
with st.sidebar:
    st.markdown("### 🛠️ Available Tools")
    st.markdown("""
    - 🧮 **Math Calculator** - Solve equations
    - 🌤️ **Weather Checker** - Get weather info
    - 📚 **Wikipedia Search** - Find knowledge
    - 🈹 **Hindi Translator** - Translate to Hindi
    """)
    
    st.markdown("---")
    st.markdown("### ⚙️ System Info")
    st.markdown("""
    **Model**: LLaMA 3.3 70B  
    **Framework**: LangGraph  
    **Architecture**: 4-Node Workflow
    """)
    
    st.markdown("---")
    st.markdown("### 🔄 How It Works")
    st.markdown("""
    1. **Input** - User query received
    2. **Chatbot** - LLM analyzes & decides
    3. **Tools** - Execute if needed
    4. **Output** - Return final response
    """)
    
    if st.button("🗑️ Clear Chat History"):
        st.session_state.messages = []
        st.rerun()
    
    st.markdown("---")
    st.markdown("### 👨‍💻 Developer")
    st.markdown("**Vedant Shende**")

# Initialize session state
if "messages" not in st.session_state:
    st.session_state.messages = []

# Display chat history
for msg in st.session_state.messages:
    role = msg.get("role", "assistant")
    content = msg.get("content", "")
    
    if role == "user":
        st.markdown(f"""
        <div class='chat-message user-message'>
            <strong>👤 You:</strong><br>{content}
        </div>
        """, unsafe_allow_html=True)
    elif role == "assistant":
        st.markdown(f"""
        <div class='chat-message assistant-message'>
            <strong>🤖 Assistant:</strong><br>{content}
        </div>
        """, unsafe_allow_html=True)
    elif role == "tool":
        st.markdown(f"""
        <div class='chat-message tool-message'>
            <strong>🔧 Tool Output:</strong><br>{content}
        </div>
        """, unsafe_allow_html=True)

# Chat input
user_input = st.chat_input("💬 Ask me anything...")

if user_input:
    # Add user message to history
    st.session_state.messages.append({"role": "user", "content": user_input})
    
    # Create initial state with message history
    initial_messages = []
    for msg in st.session_state.messages[:-1]:  # Previous messages
        if msg["role"] == "user":
            initial_messages.append(HumanMessage(content=msg["content"]))
        elif msg["role"] == "assistant":
            initial_messages.append(AIMessage(content=msg["content"]))
    
    # Add current user message
    initial_messages.append(HumanMessage(content=user_input))
    
    # Run the graph
    with st.spinner("🤔 Thinking..."):
        final_state = app.invoke({"messages": initial_messages})
    
    # Extract the final response
    response_messages = final_state["messages"]
    
    # Show tool calls if any
    for msg in response_messages:
        if hasattr(msg, "tool_calls") and msg.tool_calls:
            for tool_call in msg.tool_calls:
                tool_name = tool_call.get("name", "unknown")
                st.session_state.messages.append({
                    "role": "tool",
                    "content": f"🔧 Using tool: **{tool_name}**"
                })
    
    # Get final assistant message
    final_message = None
    for msg in reversed(response_messages):
        if isinstance(msg, AIMessage) and not hasattr(msg, "tool_calls"):
            final_message = msg.content
            break
        elif isinstance(msg, AIMessage) and msg.content:
            final_message = msg.content
            break
    
    if final_message:
        st.session_state.messages.append({"role": "assistant", "content": final_message})
    
    st.rerun()

# Footer
st.markdown("---")
st.markdown("""
<div style='text-align: center; color: #6b7280; padding: 1rem;'>
    🚀 Built with <strong>LangGraph</strong> • <strong>Groq</strong> • <strong>Streamlit</strong><br>
    © 2025 Vedant Shende
</div>
""", unsafe_allow_html=True)