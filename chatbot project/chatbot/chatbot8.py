import os
import requests
import streamlit as st
from typing import TypedDict, Annotated, Literal, Sequence
from typing_extensions import TypedDict
from langchain_groq import ChatGroq
from langchain_core.messages import HumanMessage, AIMessage, SystemMessage, ToolMessage, BaseMessage
from langgraph.graph import StateGraph, START, END
from langgraph.graph.message import add_messages
from langgraph.prebuilt import ToolNode
from IPython.display import display, Image
import json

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

# ========================= STATE DEFINITION (ReAct) =========================

class AgentState(TypedDict):
    """State of the ReAct agent workflow."""
    messages: Annotated[Sequence[BaseMessage], add_messages]
    # ReAct specific fields
    iterations: int
    max_iterations: int


# ========================= REACT AGENT NODES =========================

def input_node(state: AgentState) -> AgentState:
    """
    Input node: Initialize ReAct agent state with iteration counter.
    """
    return {
        "iterations": 0,
        "max_iterations": 5  # Prevent infinite loops
    }


def chatbot_node(state: AgentState) -> AgentState:
    """
    ReAct Chatbot Node: Implements Reasoning + Acting pattern.
    
    ReAct Loop:
    1. **Thought** - Reason about what to do next
    2. **Action** - Decide which tool to use (or finish)
    3. **Observation** - Get tool result and reason again
    
    The LLM is prompted to explicitly show its reasoning process.
    """
    messages = state["messages"]
    iterations = state.get("iterations", 0)
    
    # ReAct System Prompt with explicit reasoning instructions
    react_system_prompt = """You are a ReAct (Reasoning + Acting) agent. Follow this pattern for EVERY response:

**IMPORTANT**: You MUST think step-by-step and show your reasoning process!

## ReAct Pattern:

For each user query, follow these steps:

1. **Thought**: Analyze the query and reason about what needs to be done
   - What is the user asking?
   - Do I need to use a tool?
   - Which tool is most appropriate?

2. **Action**: Choose to either:
   - Use a tool: math_calculator, weather_checker, wikipedia_searcher, or hindi_translator
   - Respond directly if no tool is needed

3. **Observation**: After getting tool results, analyze them:
   - Is this information sufficient?
   - Do I need to use another tool?
   - Can I now provide the final answer?

## Available Tools:
- **math_calculator**: For mathematical calculations (e.g., "2+2", "15*23")
- **weather_checker**: For weather information (provide city name)
- **wikipedia_searcher**: For Wikipedia searches (provide topic)
- **hindi_translator**: For English to Hindi translation

## Examples:

**Example 1 - Single Tool Use:**
User: "What is 15 times 23?"
Thought: This is a mathematical calculation. I need to use the math_calculator tool.
Action: [Uses math_calculator with "15*23"]
Observation: The result is 345.
Thought: I have the answer, I can respond now.
Final Answer: "The result of 15 times 23 is 345."

**Example 2 - Multiple Tool Uses:**
User: "What's the weather in Paris and translate it to Hindi"
Thought: This requires two steps - first get weather, then translate.
Action: [Uses weather_checker with "Paris"]
Observation: Got weather data for Paris.
Thought: Now I need to translate this to Hindi.
Action: [Uses hindi_translator]
Observation: Got Hindi translation.
Final Answer: [Provides translated weather info]

**Example 3 - No Tool Needed:**
User: "Hello, how are you?"
Thought: This is a greeting, no tools needed.
Final Answer: "Hello! I'm doing great, thank you for asking!"

## Rules:
- ALWAYS show your reasoning process
- If you use a tool, wait for the observation before responding
- Be concise but thorough in your reasoning
- If unsure, reason through the problem step-by-step
"""
    
    # Add system message if not present
    if not any(isinstance(m, SystemMessage) for m in messages):
        messages = [SystemMessage(content=react_system_prompt)] + messages
    
    # Add iteration tracking message for context
    if iterations > 0:
        context_msg = HumanMessage(
            content=f"[ReAct Iteration {iterations}/{state.get('max_iterations', 5)}] Continue reasoning..."
        )
        messages = messages + [context_msg]
    
    # Invoke LLM with ReAct reasoning
    response = llm_with_tools.invoke(messages)
    
    # Increment iteration counter
    new_iterations = iterations + 1
    
    return {
        "messages": [response],
        "iterations": new_iterations
    }


def should_continue(state: AgentState) -> Literal["tools", "output"]:
    """
    ReAct Decision Node: Determines next step in the reasoning loop.
    
    Checks:
    1. Has max iterations been reached? → End
    2. Does the LLM want to use a tool? → Continue to tools
    3. Otherwise → Provide final answer
    """
    messages = state["messages"]
    last_message = messages[-1]
    iterations = state.get("iterations", 0)
    max_iterations = state.get("max_iterations", 5)
    
    # Safety check: Prevent infinite loops
    if iterations >= max_iterations:
        return "output"
    
    # If the LLM makes a tool call, route to tools (Action step)
    if hasattr(last_message, "tool_calls") and last_message.tool_calls:
        return "tools"
    
    # Otherwise, we have the final answer
    return "output"


def output_node(state: AgentState) -> AgentState:
    """
    Output node: Prepares final response after ReAct reasoning loop completes.
    """
    messages = state["messages"]
    iterations = state.get("iterations", 0)
    
    # If max iterations reached, add a note
    if iterations >= state.get("max_iterations", 5):
        final_msg = AIMessage(
            content="⚠️ Max reasoning iterations reached. Here's what I found:\n\n" + 
                   (messages[-1].content if messages else "No response generated.")
        )
        return {"messages": [final_msg]}
    
    return state


# ========================= BUILD REACT GRAPH =========================

# Initialize the graph
workflow = StateGraph(AgentState)

# Add nodes
workflow.add_node("input", input_node)
workflow.add_node("chatbot", chatbot_node)

# ToolNode automatically handles tool execution (Observation step)
tool_node = ToolNode(tools)
workflow.add_node("tools", tool_node)

workflow.add_node("output", output_node)

# Define the ReAct flow
workflow.add_edge(START, "input")
workflow.add_edge("input", "chatbot")

# Conditional edge: ReAct reasoning loop
# Chatbot decides: use tool (Action) or provide answer (Finish)
workflow.add_conditional_edges(
    "chatbot",
    should_continue,
    {
        "tools": "tools",      # Action → Observation
        "output": "output"     # Finish reasoning
    }
)

# After tools execute (Observation), loop back to chatbot for more reasoning
workflow.add_edge("tools", "chatbot")  # This creates the ReAct loop!

# Output is the end
workflow.add_edge("output", END)

# Compile the graph
app = workflow.compile()

# Visualize the graph
try:
    script_dir = os.path.dirname(os.path.abspath(__file__))
    image_path = os.path.join(script_dir, "graph8.png")
    with open(image_path, "wb") as f:
        f.write(app.get_graph().draw_mermaid_png())
    display(Image(image_path))
except:
    pass

# ========================= STREAMLIT UI =========================

st.set_page_config(
    page_title="LangGraph ReAct Agent",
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
    .thought-message {
        background: linear-gradient(135deg, #7c2d12 0%, #ea580c 100%);
        border-left: 4px solid #f97316;
        font-size: 0.9rem;
        font-style: italic;
    }
    .header-gradient {
        background: linear-gradient(90deg, #667eea 0%, #764ba2 50%, #f093fb 100%);
        padding: 2rem;
        border-radius: 1rem;
        text-align: center;
        margin-bottom: 2rem;
        box-shadow: 0 8px 32px rgba(102, 126, 234, 0.3);
    }
    .react-badge {
        background: linear-gradient(135deg, #f97316 0%, #ea580c 100%);
        color: white;
        padding: 0.3rem 0.8rem;
        border-radius: 1rem;
        font-size: 0.8rem;
        font-weight: bold;
        display: inline-block;
        margin-left: 0.5rem;
    }
</style>
""", unsafe_allow_html=True)

# Header
st.markdown("""
<div class='header-gradient'>
    <h1 style='color: white; margin: 0;'>🤖 LangGraph ReAct Agent <span class='react-badge'>💭 ReAct Pattern</span></h1>
    <p style='color: #f0f0f0; margin: 0.5rem 0 0 0;'>Reasoning + Acting • Powered by Groq LLaMA 3.3</p>
</div>
""", unsafe_allow_html=True)

# Sidebar
with st.sidebar:
    st.markdown("### 🧠 ReAct Pattern")
    st.markdown("""
    The agent follows a **Reasoning Loop**:
    
    1. 💭 **Thought** - Analyze the problem
    2. 🎯 **Action** - Choose a tool or respond
    3. 👁️ **Observation** - Review tool results
    4. 🔄 **Repeat** - Continue until done
    """)
    
    st.markdown("---")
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
    **Pattern**: ReAct Agent  
    **Max Iterations**: 5
    """)
    
    st.markdown("---")
    st.markdown("### 🔄 ReAct Flow")
    st.markdown("""
    ```
    Input → Chatbot (Thought)
              ↓
          Tool (Action)
              ↓
       Observation
              ↓
       Loop back to Chatbot
              ↓
          Output (Final Answer)
    ```
    """)
    
    if st.button("🗑️ Clear Chat History"):
        st.session_state.messages = []
        st.rerun()
    
    st.markdown("---")
    st.markdown("### 👨‍💻 Developer")
    st.markdown("**Vedant Shende**")
    
    st.markdown("---")
    st.markdown("### 📊 Show Reasoning")
    show_reasoning = st.checkbox("Display thought process", value=True)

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
        if show_reasoning:
            st.markdown(f"""
            <div class='chat-message tool-message'>
                <strong>🔧 Tool Action:</strong><br>{content}
            </div>
            """, unsafe_allow_html=True)
    elif role == "thought":
        if show_reasoning:
            st.markdown(f"""
            <div class='chat-message thought-message'>
                <strong>💭 Reasoning:</strong><br>{content}
            </div>
            """, unsafe_allow_html=True)

# Chat input
user_input = st.chat_input("💬 Ask me anything... (I'll show my reasoning!)")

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
    
    # Run the ReAct graph
    with st.spinner("💭 Reasoning through your question..."):
        final_state = app.invoke({"messages": initial_messages})
    
    # Extract the final response and reasoning steps
    response_messages = final_state["messages"]
    iterations = final_state.get("iterations", 0)
    
    # Track reasoning steps
    reasoning_steps = []
    
    # Process all messages to extract reasoning and tool calls
    for msg in response_messages:
        # Check for tool calls (Actions)
        if hasattr(msg, "tool_calls") and msg.tool_calls:
            for tool_call in msg.tool_calls:
                tool_name = tool_call.get("name", "unknown")
                tool_args = tool_call.get("args", {})
                st.session_state.messages.append({
                    "role": "tool",
                    "content": f"🎯 **Action**: Using **{tool_name}** with input: {tool_args}"
                })
        
        # Extract reasoning from AI messages
        if isinstance(msg, AIMessage) and msg.content and not hasattr(msg, "tool_calls"):
            # Check if this is a reasoning message
            if any(keyword in msg.content.lower() for keyword in ["thought:", "thinking", "reason", "analyzing"]):
                st.session_state.messages.append({
                    "role": "thought",
                    "content": msg.content
                })
        
        # Extract tool results (Observations)
        if isinstance(msg, ToolMessage):
            st.session_state.messages.append({
                "role": "tool",
                "content": f"👁️ **Observation**: {msg.content}"
            })
    
    # Get final assistant message
    final_message = None
    for msg in reversed(response_messages):
        if isinstance(msg, AIMessage) and msg.content:
            # Skip if it's just a tool call
            if not (hasattr(msg, "tool_calls") and msg.tool_calls and not msg.content):
                final_message = msg.content
                break
    
    if final_message:
        # Add iteration info if multiple steps were taken
        if iterations > 1:
            final_message = f"*[Completed after {iterations} reasoning steps]*\n\n{final_message}"
        
        st.session_state.messages.append({"role": "assistant", "content": final_message})
    
    st.rerun()

# Footer
st.markdown("---")
st.markdown("""
<div style='text-align: center; color: #6b7280; padding: 1rem;'>
    🚀 Built with <strong>ReAct Pattern</strong> • <strong>LangGraph</strong> • <strong>Groq</strong> • <strong>Streamlit</strong><br>
    💭 Reasoning + 🎯 Acting = 🤖 Intelligent Agent<br>
    © 2025 Vedant Shende
</div>
""", unsafe_allow_html=True)