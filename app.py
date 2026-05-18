import streamlit as st
import os
import json
from dotenv import load_dotenv
from groq import Groq

# ==========================================================
# 1. PAGE CONFIGURATION (Web UI Look)
# ==========================================================
st.set_page_config(
    page_title="ESOFT AI Campus Assistant",
    page_icon="🎓",
    layout="centered"
)

# Custom CSS to make it look like ESOFT branding
st.markdown("""
    <style>
    .main { background-color: #f5f7f9; }
    .stChatMessage { border-radius: 15px; }
    .stButton>button { width: 100%; border-radius: 20px; background-color: #0056b3; color: white; }
    </style>
    """, unsafe_allow_html=True)

# ==========================================================
# 2. CORE BACKEND LOGIC
# ==========================================================
load_dotenv()
GROQ_API_KEY = os.getenv("GROQ_API_KEY")

def get_bot_response(user_input, chat_history):
    """Connects to Groq Cloud with ESOFT Context."""
    try:
        client = Groq(api_key=GROQ_API_KEY)
        
        # Load local ESOFT knowledge
        with open('intents.json', 'r') as f:
            intents_data = json.load(f)
        
        # Build the AI message list
        system_prompt = {
            "role": "system",
            "content": f"You are the official ESOFT Metro Campus Assistant. Use this data: {json.dumps(intents_data)}"
        }
        
        messages = [system_prompt] + chat_history
        
        completion = client.chat.completions.create(
            model="llama-3.3-70b-versatile",
            messages=messages,
            temperature=0.5
        )
        return completion.choices[0].message.content
    except Exception as e:
        return f"Connection Error: {str(e)}"

# ==========================================================
# 3. STREAMLIT UI LAYOUT
# ==========================================================
st.title("🎓 ESOFT Campus Bot")
st.subheader("Your AI-powered guide to student life")

# Initialize Chat History for the web session
if "messages" not in st.session_state:
    st.session_state.messages = []

# Display existing messages from history
for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

# User input box
if prompt := st.chat_input("Ask me about ESOFT courses, branches, or help..."):
    # 1. Add user message to UI
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    # 2. Generate and display Bot response
    with st.chat_message("assistant"):
        response = get_bot_response(prompt, st.session_state.messages)
        st.markdown(response)
    
    # 3. Save to history
    st.session_state.messages.append({"role": "assistant", "content": response})

# Sidebar for extra info (Makes it look professional)
with st.sidebar:
    st.image("https://esoft.lk/wp-content/uploads/2021/08/logo.png", width=150)
    st.write("---")
    st.info("This AI bot provides instant information about ESOFT Metro Campus programs and services.")
    if st.button("Clear Chat"):
        st.session_state.messages = []
        st.rerun()