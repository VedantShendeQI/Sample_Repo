import streamlit as st
from langchain.agents import initialize_agent, Tool
from langchain_groq import ChatGroq
from langchain_core.prompts import ChatPromptTemplate

#Define the function
def check_even_odd(number:int) ->str:
    if number %2==0:
        return f"{number} is even number"
    else:
        return f"{number} iis odd number"

#Create the tool
even_odd_tool=Tool(
    name = "EvenOddChecker",
    func=lambda x: check_even_odd(int(x)),
    description="Check if number is even or odd",
)

#Create a LLm
llm =ChatGroq(
    model="llama-3.3-70b-versatile",
    api_key = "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"
)

#Initialize the agent
agent = initialize_agent(
    tools=[even_odd_tool],
    llm=llm,
    agent_type="zero-shot-react-description"
)

#streamlit UI
st.set_page_config(page_title="Even-Odd Agent",page_icon="🤖")
st.title("🤖 Simple Even-Odd Agent")
number=st.text_input("Enter a number:")

if st.button("Check"):
    if number.strip().isdigit():
        response = agent.run(f"Check if {number} is even or odd.")
        st.success(response)
    else:
        st.error("⚠️ Please enter a valid number.")