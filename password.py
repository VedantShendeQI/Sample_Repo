import streamlit as st
import re

# --------------------------------------------
# 🔐 Password Strength Checker Function
# --------------------------------------------
def check_password_strength(password):
    strength = 0
    remarks = []

    # Length check
    if len(password) < 6:
        remarks.append("Too short! Minimum 6 characters required.")
        strength += 1
    elif 6 <= len(password) <= 10:
        remarks.append("Length is moderate.")
        strength += 2
    else:
        remarks.append("Good length.")
        strength += 3

    # Character variety checks
    if re.search(r"[a-z]", password):
        strength += 1
    if re.search(r"[A-Z]", password):
        strength += 1
    if re.search(r"[0-9]", password):
        strength += 1
    if re.search(r"[@$!%*?&]", password):
        strength += 1

    # Determine final strength
    if strength <= 3:
        return "Weak", "❌ Weak Password — Try adding more variety.", "red", remarks
    elif 4 <= strength <= 5:
        return "Moderate", "🟡 Moderate Password — You can make it stronger.", "orange", remarks
    else:
        return "Strong", "✅ Strong Password — Well done!", "green", remarks


# --------------------------------------------
# 🎨 Streamlit UI Layout
# --------------------------------------------

st.set_page_config(page_title="Password Strength Checker", page_icon="🔐", layout="centered")

st.markdown("<h2 style='text-align:center;'>🔐 Password Strength Checker</h2>", unsafe_allow_html=True)
st.markdown("---")

password = st.text_input("Enter your password:", type="password")

if password:
    # Check password strength
    status, message, color, remarks = check_password_strength(password)

    # Display strength level
    st.markdown(f"### <span style='color:{color};'>Strength: {status}</span>", unsafe_allow_html=True)
    st.markdown(f"**{message}**")

    # Show remarks
    with st.expander("View detailed feedback"):
        for r in remarks:
            st.write("•", r)

    # Add progress bar based on strength
    if status == "Weak":
        st.progress(30)
    elif status == "Moderate":
        st.progress(60)
    else:
        st.progress(100)

else:
    st.info("👆 Type a password above to check its strength.")

st.markdown("---")
st.markdown("<p style='text-align:center; color:gray;'>Created by Vedant 💻</p>", unsafe_allow_html=True)
