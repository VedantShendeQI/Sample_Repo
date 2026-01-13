# assistant_app.py
# Requirements:
# pip install streamlit langchain-groq python-dotenv

import os
import streamlit as st
from langchain_groq import ChatGroq
from dotenv import load_dotenv
from datetime import datetime

# ---------------------------
# Load API key (from .env)
# ---------------------------
load_dotenv()
GROQ_API_KEY = os.getenv("GROQ_API_KEY", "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")

if not GROQ_API_KEY:
    st.warning("⚠️ GROQ_API_KEY not found. Put it in a .env file or environment variables.")

# ---------------------------
# Initialize LLM
# ---------------------------
llm = ChatGroq(model="llama-3.3-70b-versatile", api_key=GROQ_API_KEY)

# ---------------------------
# Streamlit page config & helpers
# ---------------------------
st.set_page_config(page_title="GPT-like Assistant (Demo)", page_icon="🤖", layout="wide")
st.title("🤖 GPT-like Assistant — Demo")

def build_prompt(system_prompt: str, history: list, max_tokens_context: int = 4000) -> str:
    """Format chat history + system prompt into a single prompt string."""
    pieces = [f"SYSTEM: {system_prompt.strip()}\n\n"]
    for turn in history:
        role = turn.get("role", "user")
        content = turn.get("content", "").strip()
        time = turn.get("time", "")
        if role == "user":
            pieces.append(f"USER ({time}): {content}\n")
        else:
            pieces.append(f"ASSISTANT ({time}): {content}\n")
    pieces.append("\nASSISTANT:")
    return "\n".join(pieces)

# ---------------------------
# Session state initialization
# ---------------------------
if "history" not in st.session_state:
    st.session_state.history = []

if "system_prompt" not in st.session_state:
    st.session_state.system_prompt = (
        "You are a helpful, concise, and friendly AI assistant. Answer clearly and step-by-step when useful. "
        "Be honest about limitations and tell the user when you don't know something."
    )

if "model" not in st.session_state:
    st.session_state.model = "llama-3.3-70b-versatile"

if "user_input" not in st.session_state:
    st.session_state.user_input = ""

# ---------------------------
# Sidebar: settings & controls
# ---------------------------
with st.sidebar:
    st.header("Assistant Settings")
    persona = st.text_area("System Prompt / Persona", value=st.session_state.system_prompt, height=140)
    st.session_state.system_prompt = persona

    st.write("---")
    st.write("Model (managed by Groq wrapper)")
    st.selectbox("Model", options=["llama-3.3-70b-versatile"], index=0, key="model_select", disabled=True)

    st.write("---")
    if st.button("Clear Chat"):
        st.session_state.history = []
        st.success("Chat cleared.")

    if st.button("Download Chat"):
        lines = [
            f"{t['role'].upper()} [{t['time']}]:\n{t['content']}\n\n"
            for t in st.session_state.history
        ]
        transcript = "".join(lines)
        st.download_button(
            "Save transcript (.txt)",
            transcript,
            file_name=f"assistant_chat_{datetime.now().strftime('%Y%m%d_%H%M%S')}.txt"
        )

    st.markdown("---")
    st.markdown("**Note:** This app uses a Groq LLM via `langchain_groq`.")
    st.markdown("This is a demo assistant — not a production bot.")

# ---------------------------
# Main UI: chat display and input
# ---------------------------
chat_col, util_col = st.columns([4, 1])

with chat_col:
    st.subheader("Conversation")
    if not st.session_state.history:
        st.info("Say hi! Start the conversation below.")
    else:
        for turn in st.session_state.history:
            if turn["role"] == "user":
                st.markdown(f"**You — {turn['time']}**")
                st.markdown(f"> {turn['content']}")
            else:
                st.markdown(f"**Assistant — {turn['time']}**")
                st.markdown(turn["content"])

    # input area
    user_input = st.text_area("Type your message", key="user_input", height=120)

    col1, col2, col3 = st.columns([1, 1, 4])
    with col1:
        send = st.button("Send")
    with col2:
        quick = st.button("Quick Prompt")
    with col3:
        if st.button("Examples"):
            st.info(
                "Examples:\n"
                "• Explain quantum entanglement in simple terms\n"
                "• Write a short cover letter for a product manager role\n"
                "• Give me a 3-step study plan to learn PyTorch"
            )

with util_col:
    st.subheader("Conversation utils")
    st.markdown("- System prompt controls assistant persona.")
    st.markdown("- Use **Clear Chat** in sidebar to reset.")
    st.markdown("- Save transcript for records.")
    st.markdown("---")
    st.caption("Assistant demo — tune the system prompt to change behavior.")

# ---------------------------
# Quick prompt handler
# ---------------------------
if quick:
    st.session_state.user_input = "Give me a concise summary of Alzheimer's disease in 4 bullet points."
    st.rerun()

# ---------------------------
# Conversation logic
# ---------------------------
if send and st.session_state.user_input.strip():
    text = st.session_state.user_input.strip()

    # Add user turn
    t = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    st.session_state.history.append({"role": "user", "content": text, "time": t})

    # Build prompt
    prompt = build_prompt(st.session_state.system_prompt, st.session_state.history)

    # Call model
    try:
        response = llm.invoke(prompt)
        assistant_text = response.content.strip()
    except Exception as e:
        assistant_text = f"⚠️ Error calling LLM: {e}"

    # Add assistant turn
    t2 = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    st.session_state.history.append({"role": "assistant", "content": assistant_text, "time": t2})

    # Clear input safely
    st.session_state.user_input = ""
    st.rerun()

# ---------------------------
# Footer / Disclaimer
# ---------------------------
st.markdown("---")
st.markdown("⚠️ **Disclaimer:** This assistant is a demo using an LLM. It may hallucinate or be incorrect.")
