
import os
import streamlit as st
from dotenv import load_dotenv
from langchain_groq import ChatGroq
from langchain.agents import initialize_agent
from langchain.prompts import ChatPromptTemplate
from langchain.chains import LLMChain



load_dotenv()
GROQ_API_KEY = os.getenv("GROQ_API_KEY")

llm = ChatGroq(model="llama-3.3-70b-versatile", groq_api_key=GROQ_API_KEY)



#### Restaurent Menu ####
MENU ={
    # 🥗 Starters
    "Garlic Bread": 120,
    "Cheese Balls": 150,
    "French Fries": 100,
    "Veg Nachos": 180,
    "Paneer Tikka": 220,
    "Chicken Wings": 250,
    "Spring Rolls": 160,
    "Hakka Noodles (Starter Bowl)": 140,

    # 🍕 Main Course - Vegetarian
    "Margherita Pizza": 250,
    "Farmhouse Pizza": 320,
    "Paneer Butter Masala with Naan": 280,
    "Veg Biryani": 240,
    "Veggie Burger": 160,
    "Paneer Sandwich": 140,
    "Pasta Alfredo": 220,
    "Pasta Arrabiata": 220,

    # 🍗 Main Course - Non-Vegetarian
    "Chicken Biryani": 300,
    "Butter Chicken with Naan": 350,
    "Chicken Burger": 200,
    "Grilled Chicken Steak": 380,
    "Pepperoni Pizza": 350,
    "Fish & Chips": 340,

    # ☕ Hot Beverages
    "Cappuccino": 100,
    "Espresso": 90,
    "Cafe Latte": 120,
    "Masala Chai": 50,
    "Hot Chocolate": 120,
    "Green Tea": 80,

    # 🥤 Cold Beverages
    "Cold Coffee": 90,
    "Lemon Iced Tea": 80,
    "Fresh Lime Soda": 70,
    "Strawberry Milkshake": 150,
    "Oreo Shake": 170,
    "Mango Smoothie": 160,

    # 🍨 Desserts
    "Chocolate Brownie": 150,
    "Ice Cream Sundae": 130,
    "Cheesecake": 200,
    "Red Velvet Pastry": 160,
    "Tiramisu": 220,
    "Gulab Jamun (2 pcs)": 90,
    "Rasmalai": 120
}



#streamlit UI
st.set_page_config(page_title ="🍽️ Restaurant Billing System", layout ="centered")
st.markdown("<h1 style='text-align: center; color:#ff4b4b;'> 🍴 Welcome to AI Restaurant 🍴</h1>",unsafe_allow_html =True)
st.write("### Menu (Select items to order):")

selected_items = st.multiselect("Choose your food items:", list(MENU.keys()))


quantities={}
for item in selected_items:
    quantities[item] = st.number_input(f"Enter quantity for {item}:", min_value=1, value=1, step=1)



##Agent for Natural Language Order

prompt=ChatPromptTemplate.from_template("""
#You are a restaurant ordering assistant.
#User will type food order in natural language. Extract items and quantities clearly.
#Menu with prices: {menu}
#User order: {order}
#Answer strictly in JSON format with "items" as key.
#Example:
#{{"items": {{"Masala Chai":2,"Paneer Tikka":1}}}}

""")
order_chain = LLMChain(llm=llm, prompt=prompt)

nl_order = st.text_input("Or, just type your order (e.g., '2 burgers and 1 cold drink'):")

order_from_ai={}
if nl_order:
    ai_response =order_chain.run(menu=MENU,order=nl_order)
    try:
        order_from_ai = eval(ai_response)
    except:
        st.error("⚠️ AI failed to parse order. Please try again.")

if st.button("Generate Bill"):
    # Combine manual + AI orders
    final_order = {}

    # From dropdown selection
    for item, qty in quantities.items():
        final_order[item] = final_order.get(item, 0) + qty

    # From AI extraction
    if order_from_ai:
        for item, qty in order_from_ai.get("items", {}).items():
            if item in MENU:
                final_order[item] = final_order.get(item, 0) + qty

    if not final_order:
        st.warning("Please select items or type your order.")
    else:
        # Calculate total
        bill_lines = []
        total = 0
        for item, qty in final_order.items():
            price = MENU[item] * qty
            bill_lines.append(f"{item} x {qty} = ₹{price}")
            total += price

        # Display Bill
        st.markdown("---")
        st.markdown("<h2 style='text-align:center;'>🧾 AI Restaurant Bill</h2>", unsafe_allow_html=True)
        st.markdown("<h3 style='text-align:center;'>🍕 Foodies Paradise 🍕</h3>", unsafe_allow_html=True)

        for line in bill_lines:
            st.write(line)

        st.write("### Total = ₹", total)

        st.markdown("<h3 style='text-align:center;'>🙏 Thank You! Visit Again 🙏</h3>", unsafe_allow_html=True)
