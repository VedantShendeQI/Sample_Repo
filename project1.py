# app.py
import os
import streamlit as st
from langchain_groq import ChatGroq
from langchain.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnablePassthrough
from dotenv import load_dotenv
load_dotenv()


# Set API Key (make sure to set this in your environment or Streamlit secrets)

api_key = os.environ.get("GROK_API_KEY")

# Initialize LLM
llm = ChatGroq(
    model="llama-3.3-70b-versatile",
    api_key=api_key,

)

# Prompt Template
template = """
You are an expert event management planner.
The user has a budget of {budget} and wants to organize an event.

Event details:
- Type of event: {event_type}
- Number of guests: {guests}
- Location preference: {location}

Your task:
1. Create a detailed event plan within the given budget.
2. Suggest venue options, decoration, catering, entertainment, and logistics.
3. Show budget allocation for each category.
4. Provide a timeline (what happens before and on event day).
5.Also provide the event manager contact no. and there information.
"""

prompt = ChatPromptTemplate.from_template(template)

# Chain
event_planner_chain = (
    RunnablePassthrough.assign(
        budget=lambda x: x['budget'],
        event_type=lambda x: x['event_type'],
        guests=lambda x: x['guests'],
        location=lambda x: x['location']
    )
    | prompt
    | llm
)

# ---------- STREAMLIT FRONTEND ----------
st.set_page_config(page_title="Event Planner Agent", page_icon="🎉", layout="wide")
st.title("🎉 Event Planner AI")
st.write("Plan your event smartly with AI-powered suggestions.")

# Input form
with st.form("event_form"):
    budget = st.number_input("Enter your budget", min_value=50000, step=500)
    event_type = st.text_input("Enter event type (e.g., Wedding, Birthday, Conference)")
    guests = st.number_input("Number of guests", min_value=1, step=1)
    location = st.text_input("Preferred location")
    submitted = st.form_submit_button("Plan Event")

# Run the chain when form is submitted
if submitted:
    with st.spinner("Generating your event plan..."):
        response = event_planner_chain.invoke({
            "budget": budget,
            "event_type": event_type,
            "guests": guests,
            "location": location
        })
    st.subheader("📋 Event Plan")
    st.write(response.content)
