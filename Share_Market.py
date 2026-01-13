import os
import streamlit as st
from langchain_groq import ChatGroq
from langchain.prompts import ChatPromptTemplate
from langgraph.graph import StateGraph,END
from langchain_community.tools import DuckDuckGoSearchRun
from langchain.agents import initialize_agent
from dotenv import load_dotenv

load_dotenv()
api_key = os.environ.get("GROQ_API_KEY")


#intialise llm
llm=ChatGroq(
    model="llama-3.3-70b-versatile",
    api_key=api_key,
)
Search = DuckDuckGoSearchRun()

#Agent prompts
news_prompts=ChatPromptTemplate.from_template(
    """You are a Market News Agent.
Analyze and summarize the most recent financial news for the company/stock: {company}.
Use the following rules:
- Give 3–5 bullet point summary
- Mention major events (earnings, mergers, new product launches, regulations, lawsuits, etc.)
- Highlight if the news impact is **short-term** or **long-term**
Here is the news data:
{news}
    """
)

sentiment_prompts=ChatPromptTemplate.from_template(
    """
    You are a Sentiment Analysis Agent.
Analyze the following company news summary:
{summary}

Rules:
- Provide sentiment classification: Positive / Negative / Neutral
- Give a sentiment score between -1 (very negative) and +1 (very positive)
- Write a 2–3 line reasoning for the classification
    """
)

advice_prompts=ChatPromptTemplate.from_template(
    """
    You are an Investment Advice Agent.
Using the sentiment: {sentiment} and summary: {summary}

Provide:
1. Short-term outlook (next few weeks)
2. Long-term outlook (6 months+)
3. 2–3 potential risks to be aware of
4. General suggestions for investors (e.g., diversification, risk management)
5. Also Provide the Future Target price of the company.
6. Give suggestion it is better to invest in this stock or not

⚠️ Important: This is for educational purposes only, not financial advice.
    """
)

# Agent Function
def news_agent(state):
    news_data = Search.run(state["company"]+"stock market news")
    result = llm.invoke(news_prompts.format(company=state["company"],news=news_data))
    state["summary"]=result.content
    return state

def sentiment_agent(state):
    result =llm.invoke(sentiment_prompts.format(summary=state["summary"]))
    state["sentiment"]= result.content
    return state

def advice_agent(state):
    result = llm.invoke(advice_prompts.format(sentiment=state["sentiment"], summary=state["summary"]))
    state["advice"] = result.content
    return state


#Build langGraph Work Flow
workflow = StateGraph(dict)

workflow.add_node("news", news_agent)
workflow.add_node("sentiment",sentiment_agent)
workflow.add_node("advice",advice_agent)

workflow.set_entry_point("news")

workflow.add_edge("news", "sentiment")
workflow.add_edge("sentiment", "advice")
workflow.add_edge("advice",END)

app = workflow.compile()



# Streamlit UI
# -----------------------------
st.set_page_config(page_title="AI Share Market Assistant", page_icon="📈", layout="wide")

st.title("📈 AI Share Market Assistant ")
st.markdown("Enter a company/stock name, and the AI agents will fetch **News → Sentiment → Advice**.")
#st.image("C:\Users\Vedant Shende\Downloads\share market1.jpg",
         #caption="Stock Market AI Analysis", use_column_width=True)

# Input box
company = st.text_input("Enter Company/Stock Name:", "")

if st.button("Analyze 🚀"):
    if company.strip() == "":
        st.warning("⚠️ Please enter a company name.")
    else:
        with st.spinner("🤖 Agents analyzing market data..."):
            final_result = app.invoke({"company": company})

        st.success("✅ Analysis Completed!")

        col1, col2, col3 = st.columns(3)

        with col1:
            st.subheader("📰 Market News")
            st.write(final_result.get("summary", ""))

        with col2:
            st.subheader("📊 Sentiment")
            st.write(final_result.get("sentiment", ""))

        with col3:
            st.subheader("💡 General Suggestions")
            st.write(final_result.get("advice", ""))

# Footer
st.markdown("---")
st.markdown("⚠️ Disclaimer: This is an **educational demo**, not financial advice.")