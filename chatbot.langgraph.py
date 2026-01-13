import os
import streamlit as st
from typing import TypedDict, Optional

from langchain_groq import ChatGroq
from langchain.tools import tool

from langgraph.graph import StateGraph, END, START



#Define Tools

def basic_math_solver(expression: str) -> str:
    """Safely evaluate basic math expressions."""
    try:
        # Use a restricted eval environment
        result = eval(expression, {"__builtins__": {}})
        return f"The result of '{expression}' is {result}"
    except Exception as e:
        return f"Error: invalid math expression ({e})"


def fake_weather_tool(city: str) -> str:

    weather_data = {
        "pune": "☀️ 32°C, Sunny",
        "mumbai": "🌧️ 28°C, Rainy",
        "delhi": "🌤️ 30°C, Partly cloudy",
    }
    return weather_data.get(city.lower(), "Weather data not available for that city.")


def fake_wikipedia_search(query: str) -> str:

    facts = {
        "ai": "Artificial Intelligence (AI) is a field of computer science that focuses on creating intelligent machines.",
        "langchain": "LangChain is a framework for developing applications powered by language models.",
        "python": "Python is a versatile programming language widely used for AI, data science, and web development.",
    }
    return facts.get(query.lower(), "Sorry, I don't have that info right now.")


def simple_translator(text: str) -> str:

    translations = {
        "hello": {"hindi": "नमस्ते", "marathi": "नमस्कार"},
        "good morning": {"hindi": "सुप्रभात", "marathi": "शुभ प्रभात"},
    }
    text_lower = text.lower().strip()
    for key, value in translations.items():
        if key in text_lower:
            if "hindi" in text_lower:
                return f"'{key}' in Hindi is '{value['hindi']}'"
            elif "marathi" in text_lower:
                return f"'{key}' in Marathi is '{value['marathi']}'"
    return "Sorry, translation not available."


# Wrap tools in Tool objects (if needed)
tools = [
    Tool(name="MathSolver", func=basic_math_solver, description="Solve basic math expressions"),
    Tool(name="WeatherTool", func=fake_weather_tool, description="Get fake weather for a city"),
    Tool(name="WikiInfo", func=fake_wikipedia_search, description="Get short info about a topic"),
    Tool(name="Translator", func=simple_translator, description="Translate English text to Hindi or Marathi"),
]


# Define the State schema

class ChatState(TypedDict, total=False):
    """State schema for the chatbot graph."""
    user_input: str
    output: str



# Setup the LLM

GROQ_API_KEY = os.getenv("GROQ_API_KEY", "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")
llm = ChatGroq(model="llama-3.3-70b-versatile", api_key=GROQ_API_KEY)


# Define the chatbot node

def chatbot_node(state: ChatState) -> ChatState:
    user_text = state.get("user_input", "")
    user_lower = user_text.lower().strip()

    # Decide which tool to call (simple heuristic)
    if any(w in user_lower for w in ["weather", "temperature", "rain"]):
        # Assume last word is city name
        tokens = user_lower.split()
        city = tokens[-1] if tokens else ""
        out = fake_weather_tool(city)
        return {"output": out}
    elif any(op in user_lower for op in ["+", "-", "*", "/"]):
        return {"output": basic_math_solver(user_text)}
    elif "translate" in user_lower:
        return {"output": simple_translator(user_text)}
    elif "who is" in user_lower or "what is" in user_lower:
        # strip leading phrase
        topic = user_lower.replace("who is", "").replace("what is", "").strip()
        return {"output": fake_wikipedia_search(topic)}
    else:
        # fallback to LLM
        resp = llm.invoke(f"Answer the question: {user_text}")
        return {"output": resp.content}


#Build the StateGraph

graph = StateGraph(ChatState)

graph.add_node("Chatbot", chatbot_node)

graph.set_entry_point("Chatbot")

graph.add_edge("Chatbot", END)

app_graph = graph.compile()

#Streamlit UI

st.set_page_config(page_title="LangGraph Chatbot", page_icon="🤖")
st.title("🤖 LangGraph Multi-Tool Chatbot")

user_query = st.text_input("Ask me something:")

if st.button("Ask"):
    if user_query.strip():
        init_state: ChatState = {"user_input": user_query}
        result_state = app_graph.invoke(init_state)
        output = result_state.get("output", "")
        st.success(output)
    else:
        st.warning("Please enter a message.")
