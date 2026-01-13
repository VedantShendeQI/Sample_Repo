import streamlit as st
import random

# --------------------------
# 20 General Knowledge Questions
# --------------------------
QUESTIONS = [
    {"question": "What is the capital city of France?",
     "options": ["Berlin", "Madrid", "Paris", "Rome"],
     "answer": "Paris"},

    {"question": "Who wrote the national anthem of India?",
     "options": ["Rabindranath Tagore", "Mahatma Gandhi", "Jawaharlal Nehru", "Bankim Chandra Chatterjee"],
     "answer": "Rabindranath Tagore"},

    {"question": "Which planet is known as the Red Planet?",
     "options": ["Earth", "Venus", "Mars", "Jupiter"],
     "answer": "Mars"},

    {"question": "What is the chemical symbol for water?",
     "options": ["O2", "H2O", "CO2", "HO"],
     "answer": "H2O"},

    {"question": "Who is known as the Father of the Nation in India?",
     "options": ["Subhas Chandra Bose", "Mahatma Gandhi", "Sardar Patel", "Bhagat Singh"],
     "answer": "Mahatma Gandhi"},

    {"question": "Which is the largest ocean on Earth?",
     "options": ["Indian Ocean", "Atlantic Ocean", "Arctic Ocean", "Pacific Ocean"],
     "answer": "Pacific Ocean"},

    {"question": "In which year did India get independence?",
     "options": ["1947", "1950", "1939", "1962"],
     "answer": "1947"},

    {"question": "Which gas do plants absorb from the atmosphere?",
     "options": ["Oxygen", "Carbon Dioxide", "Nitrogen", "Hydrogen"],
     "answer": "Carbon Dioxide"},

    {"question": "Who invented the light bulb?",
     "options": ["Alexander Graham Bell", "Thomas Edison", "Albert Einstein", "Isaac Newton"],
     "answer": "Thomas Edison"},

    {"question": "Which country is known as the Land of the Rising Sun?",
     "options": ["China", "Australia", "Japan", "Thailand"],
     "answer": "Japan"},

    {"question": "Who discovered gravity?",
     "options": ["Isaac Newton", "Galileo Galilei", "Albert Einstein", "Nikola Tesla"],
     "answer": "Isaac Newton"},

    {"question": "Which continent is the largest by area?",
     "options": ["Africa", "Asia", "Europe", "North America"],
     "answer": "Asia"},

    {"question": "Which is the smallest bone in the human body?",
     "options": ["Stapes", "Femur", "Ulna", "Radius"],
     "answer": "Stapes"},

    {"question": "Who was the first President of the United States?",
     "options": ["Abraham Lincoln", "George Washington", "Thomas Jefferson", "John Adams"],
     "answer": "George Washington"},

    {"question": "Which Indian cricketer is known as the 'God of Cricket'?",
     "options": ["Virat Kohli", "Sachin Tendulkar", "Kapil Dev", "MS Dhoni"],
     "answer": "Sachin Tendulkar"},

    {"question": "What is the boiling point of water at sea level?",
     "options": ["100°C", "90°C", "120°C", "80°C"],
     "answer": "100°C"},

    {"question": "Which is the largest desert in the world?",
     "options": ["Sahara Desert", "Arabian Desert", "Gobi Desert", "Antarctica"],
     "answer": "Antarctica"},

    {"question": "What is the national flower of India?",
     "options": ["Rose", "Lotus", "Lily", "Sunflower"],
     "answer": "Lotus"},

    {"question": "Who painted the Mona Lisa?",
     "options": ["Leonardo da Vinci", "Pablo Picasso", "Vincent van Gogh", "Michelangelo"],
     "answer": "Leonardo da Vinci"},

    {"question": "Which planet is known for its rings?",
     "options": ["Jupiter", "Uranus", "Saturn", "Neptune"],
     "answer": "Saturn"},
]

# --------------------------
# Streamlit UI Setup
# --------------------------
st.set_page_config(page_title="General Knowledge Quiz", page_icon="🧠", layout="centered")
st.title("🧠 General Knowledge Quiz")
st.markdown("### Test your GK skills with 10 random questions each time!")

# Initialize session state
if "index" not in st.session_state:
    st.session_state.index = 0
if "score" not in st.session_state:
    st.session_state.score = 0
if "answers" not in st.session_state:
    st.session_state.answers = {}
if "selected_questions" not in st.session_state:
    # Randomly select 10 unique questions out of 20
    st.session_state.selected_questions = random.sample(QUESTIONS, 10)

# Get current question
current_index = st.session_state.index
if current_index < len(st.session_state.selected_questions):
    q = st.session_state.selected_questions[current_index]
    st.subheader(f"Question {current_index + 1} of {len(st.session_state.selected_questions)}")
    st.write(q["question"])

    # Display options
    choice = st.radio("Choose your answer:", q["options"], key=f"q{current_index}")

    # Submit button
    if st.button("Submit Answer"):
        if choice == q["answer"]:
            st.success("✅ Correct!")
            st.session_state.score += 1
        else:
            st.error(f"❌ Wrong! The correct answer is **{q['answer']}**")

        st.session_state.answers[q["question"]] = choice
        st.session_state.index += 1
        st.rerun()

else:
    # Quiz Completed
    st.balloons()
    st.success("🎉 Quiz Completed!")
    st.markdown(f"### 🏆 Final Score: **{st.session_state.score} / {len(st.session_state.selected_questions)}**")

    # Review answers
    with st.expander("📋 Review Your Answers"):
        for q, ans in st.session_state.answers.items():
            correct = next(item["answer"] for item in QUESTIONS if item["question"] == q)
            st.write(f"**Q:** {q}")
            st.write(f"Your Answer: {ans}")
            st.write(f"Correct Answer: {correct}")
            st.write("---")

    # Restart button
    if st.button("Restart Quiz 🔁"):
        for key in list(st.session_state.keys()):
            del st.session_state[key]
        st.rerun()
