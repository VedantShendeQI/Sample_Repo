
import os
import streamlit as st
from dotenv import load_dotenv
from langchain.prompts import ChatPromptTemplate
from langchain_groq import ChatGroq
from langchain.agents import initialize_agent, Tool
from langchain_community.tools import DuckDuckGoSearchRun

# Load environment variables
load_dotenv()
GROQ_API_KEY = os.getenv("GROQ_API_KEY")
print(os.getenv("GROQ_API_KEY"))


# Initialize LLM
llm = ChatGroq(
    model="llama-3.3-70b-versatile",
    api_key=GROQ_API_KEY

)

# Initialize search tool
search = DuckDuckGoSearchRun()
tools = [
    Tool(
        name="Cricket Search",
        func=search.run,
        description="Useful for answering cricket-related questions like live scores, upcoming matches, player stats, and news."
                    "Model should give answer in descriptive way and in proper format."
                    
                    "if points table is asked it should create the answer in table format."

    )
]

# Create the agent
agent = initialize_agent(
    tools=tools,
    llm=llm,
    agent="zero-shot-react-description",
    verbose=True,
    handle_parsing_errors=True
)

# ----------------- Streamlit UI -----------------
st.set_page_config(page_title="🏏 Cricket Chatbot", page_icon="🏏")
st.title("🏏 Cricket Chatbot")
st.write("Ask me anything about cricket - players, matches, records, rules, history, stats, points table, etc.")

# Initialize chat history once
if "chat_history" not in st.session_state:
    st.session_state["chat_history"] = []

# Input box
user_question = st.text_input("Ask your cricket question:")

if user_question:
    with st.spinner("Fetching answer..."):
        try:
            response = agent.run(user_question)
        except Exception as e:
            response = f"⚠️ Error: {str(e)}"

    # Save to history
    st.session_state["chat_history"].append(("You", user_question))
    st.session_state["chat_history"].append(("Bot", response))

# Display chat history
for speaker, msg in st.session_state["chat_history"]:
    if speaker == "You":
        st.markdown(f"**🧑 {speaker}:** {msg}")
    else:
        st.markdown(f"**🤖 {speaker}:** {msg}")
