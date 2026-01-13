import streamlit as st
from guardrails import Guard
from pydantic import BaseModel, Field

# ----------------- Guardrails Schema -----------------
class AnswerSchema(BaseModel):
    answer: str = Field(description="Concise answer to user query")
    sources: str = Field(description="Sources or context used for answer")

guard = Guard.from_pydantic(AnswerSchema)

# ----------------- Dummy Evaluator -----------------
def dummy_evaluator(answer, context):
    """
    Simulates faithfulness score
    """
    return 1.0 if context[0].lower() in answer.lower() else 0.5

# ----------------- Streamlit UI -----------------
st.title("Guardrails + Evaluation Demo")
st.write("Enter your question below and see the Guardrails in action.")

# User input
user_query = st.text_input("Your Query:")

if user_query:
    # ----------------- Mock LLM Response -----------------
    # Replace this with real LLM call if needed
    mock_llm_response = f"""
    {{
      "answer": "LangChain is a framework for building applications powered by large language models.",
      "sources": "LangChain official docs"
    }}
    """

    # ----------------- Apply Guardrails -----------------
    parsed = guard.parse(mock_llm_response)
    parsed_data = parsed.validated_output

    st.subheader("✅ Guardrails Validated Response")
    st.json(parsed_data)

    # ----------------- Dummy Evaluation -----------------
    evaluation_score = dummy_evaluator(
        answer=parsed_data["answer"],
        context=[parsed_data["sources"]]
    )
    st.subheader("📊 Evaluation Score")
    st.write(evaluation_score)
