import os
import streamlit as st
from dotenv import load_dotenv
from langchain_groq import ChatGroq
from langchain.prompts import ChatPromptTemplate
from langchain.chains import LLMChain
from reportlab.lib.pagesizes import A4
from reportlab.pdfgen import canvas
from datetime import datetime

# Load API Key
load_dotenv()
GROQ_API_KEY = os.getenv("GROQ_API_KEY")

llm = ChatGroq(model="llama-3.3-70b-versatile", groq_api_key=GROQ_API_KEY)

#### Restaurant Menu ####
MENU = {
    "Garlic Bread": 120, "Cheese Balls": 150, "French Fries": 100, "Veg Nachos": 180,
    "Paneer Tikka": 220, "Chicken Wings": 250, "Spring Rolls": 160, "Hakka Noodles (Starter Bowl)": 140,
    "Margherita Pizza": 250, "Farmhouse Pizza": 320, "Paneer Butter Masala with Naan": 280, "Veg Biryani": 240,
    "Veggie Burger": 160, "Paneer Sandwich": 140, "Pasta Alfredo": 220, "Pasta Arrabiata": 220,
    "Chicken Biryani": 300, "Butter Chicken with Naan": 350, "Chicken Burger": 200,
    "Grilled Chicken Steak": 380, "Pepperoni Pizza": 350, "Fish & Chips": 340,
    "Cappuccino": 100, "Espresso": 90, "Cafe Latte": 120, "Masala Chai": 50,
    "Hot Chocolate": 120, "Green Tea": 80,
    "Cold Coffee": 90, "Lemon Iced Tea": 80, "Fresh Lime Soda": 70, "Strawberry Milkshake": 150,
    "Oreo Shake": 170, "Mango Smoothie": 160,
    "Chocolate Brownie": 150, "Ice Cream Sundae": 130, "Cheesecake": 200,
    "Red Velvet Pastry": 160, "Tiramisu": 220, "Gulab Jamun (2 pcs)": 90, "Rasmalai": 120
}

# 🎨 Custom CSS for styling
st.markdown("""
    <style>
        body {
            background-color: #f9f5f0;
        }
        .title {
            text-align: center;
            color: #e63946;
            font-size: 42px;
            font-weight: bold;
        }
        .subtitle {
            text-align: center;
            color: #457b9d;
            font-size: 22px;
        }
        .bill-box {
            background: #fff3e6;
            padding: 20px;
            border-radius: 15px;
            box-shadow: 0px 4px 10px rgba(0,0,0,0.1);
        }
        .bill-item {
            text-align: center;
            font-size: 18px;
            color: #1d3557;
        }
        .total {
            text-align: center;
            font-size: 24px;
            font-weight: bold;
            color: #e63946;
            margin-top: 10px;
        }
        .thankyou {
            text-align: center;
            font-size: 20px;
            color: #2a9d8f;
            font-style: italic;
        }
    </style>
""", unsafe_allow_html=True)

# Streamlit UI
st.set_page_config(page_title="🍽️ Restaurant Billing System", layout="centered")
st.markdown("<h1 class='title'> 🍴 Welcome to AI Restaurant 🍴</h1>", unsafe_allow_html=True)
st.markdown("<h3 class='subtitle'>Select items from the menu below 👇</h3>", unsafe_allow_html=True)

# Show prices along with items
menu_with_price = [f"{item} - ₹{price}" for item, price in MENU.items()]
selected_items = st.multiselect("Choose your food items:", menu_with_price)

# Extract actual item names
selected_item_names = [item.split(" - ₹")[0] for item in selected_items]

quantities = {}
for item in selected_item_names:
    quantities[item] = st.number_input(f"Enter quantity for {item}:", min_value=1, value=1, step=1)

# Agent for Natural Language Order
prompt = ChatPromptTemplate.from_template("""
You are a restaurant ordering assistant.
User will type food order in natural language. Extract items and quantities clearly.
Menu with prices: {menu}
User order: {order}
Answer strictly in JSON format with "items" as key.
Example:
{{"items": {{"Masala Chai":2,"Paneer Tikka":1}}}}
""")
order_chain = LLMChain(llm=llm, prompt=prompt)

nl_order = st.text_input("💬 Or, just type your order (e.g., '2 burgers and 1 cold drink'): ")

order_from_ai = {}
if nl_order:
    ai_response = order_chain.run(menu=MENU, order=nl_order)
    try:
        order_from_ai = eval(ai_response)
    except:
        st.error("⚠️ AI failed to parse order. Please try again.")

# PDF Generator
def generate_pdf(final_order, total):
    filename = "../Restaurant_Bill.pdf"
    c = canvas.Canvas(filename, pagesize=A4)
    width, height = A4

    # Header
    c.setFont("Helvetica-Bold", 20)
    c.drawCentredString(width / 2, height - 50, "🍴 Foodies Paradise 🍴")
    c.setFont("Helvetica", 14)
    c.drawCentredString(width / 2, height - 75, "AI Generated Bill")

    # Date & Time
    now = datetime.now().strftime("%d-%m-%Y %H:%M:%S")
    c.setFont("Helvetica", 12)
    c.drawCentredString(width / 2, height - 100, f"Date & Time: {now}")

    # Table Header
    c.setFont("Helvetica-Bold", 12)
    c.drawCentredString(width / 4, height - 140, "Item")
    c.drawCentredString(width / 2, height - 140, "Qty")
    c.drawCentredString(3 * width / 4, height - 140, "Total")

    # Table Items
    y = height - 165
    c.setFont("Helvetica", 12)
    for item, qty in final_order.items():
        total_price = MENU[item] * qty
        c.drawCentredString(width / 4, y, item)
        c.drawCentredString(width / 2, y, str(qty))
        c.drawCentredString(3 * width / 4, y, f"₹{total_price}")
        y -= 20

    # Final Amount
    c.setFont("Helvetica-Bold", 14)
    c.drawCentredString(width / 2, y - 20, f"Final Amount: ₹{total}")

    # Footer
    c.setFont("Helvetica-Oblique", 12)
    c.drawCentredString(width / 2, 50, "🙏 Thank You! Visit Again 🙏")

    c.save()
    return filename

# Generate Bill Button
if st.button("✨ Generate Bill"):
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
        st.warning("⚠️ Please select items or type your order.")
    else:
        total = sum(MENU[item] * qty for item, qty in final_order.items())

        st.markdown("<div class='bill-box'>", unsafe_allow_html=True)
        st.markdown("<h2 style='text-align:center; color:#e76f51;'>🧾 AI Restaurant Bill</h2>", unsafe_allow_html=True)

        # Show items in a styled format
        for item, qty in final_order.items():
            st.markdown(f"<p class='bill-item'>{item} x {qty} = ₹{MENU[item] * qty}</p>", unsafe_allow_html=True)

        st.markdown(f"<p class='total'>Total = ₹{total}</p>", unsafe_allow_html=True)
        st.markdown("</div>", unsafe_allow_html=True)

        # Generate PDF
        pdf_file = generate_pdf(final_order, total)
        with open(pdf_file, "rb") as f:
            st.download_button("⬇️ Download PDF Bill", f, file_name=pdf_file, mime="application/pdf")

        st.markdown("<p class='thankyou")
