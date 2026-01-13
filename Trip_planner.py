from langchain_groq import ChatGroq
from langchain.prompts import ChatPromptTemplate
from langchain.chains import LLMChain
import os
from dotenv import load_dotenv
load_dotenv()
import streamlit as st

# Verify that the environment variable is set
api_key = os.environ.get("GROK_API_KEY")


#define the llm model
llm = ChatGroq(
    model="llama-3.3-70b-versatile",
    api_key=api_key
)


template = """
You are a travel planner agent.
The user has a budget of {budget}.
Create a detailed trip plan within this budget.
Include destinations, transport, stay, food, and activities.
Show how the budget is allocated. The budget is in Indian Currency INR.
And trip should be within budget.
"""
prompt = ChatPromptTemplate.from_template(template)

budget=int(input("Enter your budget: "))
response = Trip_planner.run(budget=budget)
destination=input("Enter your dream destination : ")
#create the chain
trip_planner =LLMChain(llm=llm,prompt=prompt)

#run the agent
response = trip_planner.run(destination)
print(response)

st.set_page_config(page_title="🧳 Trip Planner", layout="centered")
st.title("🧳 AI Trip Planner Agent")

# User inputs
budget = st.number_input("Enter your budget (INR):", min_value=3000, step=500)
destination = st.text_input("Enter your dream destination:")

# Generate Plan
if st.button("Plan My Trip"):
    with st.spinner("Planning your trip..."):
        response = trip_planner.run(budget=budget)
        st.success("✅ Your Trip Plan:")
        st.write(response)