import streamlit as st
from langchain.agents import initialize_agent, Tool
from langchain.prompts import PromptTemplate
from langchain.chains import LLMChain
from langchain_groq import ChatGroq
import math

#initialize Groq LLM
llm = ChatGroq(
    model="llama-3.1-70b-versatile",
    temperature=0.3
)

# --------Calculator Tool -------------
def calculator_tool(query:str):
    """Perform arithmatic operations safely."""

    try:
        result = eval(query)
        return f"The result is {result}"
    except Exception as e:
        return f"Error:{e}"

#----------Logic Resoning Tool---