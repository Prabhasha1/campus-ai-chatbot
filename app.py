import streamlit as st
import torch
import json
import random
import os
from groq import Groq
from dotenv import load_dotenv
from model import NeuralNet
from nltk_utils import bag_of_words, tokenize

load_dotenv()
client = Groq(api_key=os.getenv("GROQ_API_KEY"))

st.set_page_config(page_title="Campus AI", page_icon="🎓")
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

# Load local AI data
with open('intents.json', 'r') as f:
    intents = json.load(f)
data = torch.load("data.pth")
model = NeuralNet(data["input_size"], data["hidden_size"], data["output_size"]).to(device)
model.load_state_dict(data["model_state"])
model.eval()

st.title("🎓 Campus AI Assistant")

if "messages" not in st.session_state:
    st.session_state.messages = []

for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

if prompt := st.chat_input("Ask me anything..."):
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    # 1. Check Local AI first
    sentence = tokenize(prompt)
    X = bag_of_words(sentence, data['all_words'])
    X = torch.from_numpy(X.reshape(1, X.shape[0])).to(device)
    output = model(X)
    _, predicted = torch.max(output, dim=1)
    tag = data['tags'][predicted.item()]
    probs = torch.softmax(output, dim=1)
    prob = probs[0][predicted.item()]

    response = ""
    # Set high confidence (90%) for local facts 
    if prob.item() > 0.90:
        for intent in intents['intents']:
            if tag == intent["tag"]:
                response = random.choice(intent['responses'])

    # 2. If Local AI is unsure, fallback to Groq 
    if response == "":
        try:
            chat_completion = client.chat.completions.create(
                model="llama3-8b-8192",
                messages=[{"role": "user", "content": prompt}]
            )
            response = chat_completion.choices[0].message.content
        except Exception as e:
            response = "I'm having trouble connecting to my general brain. Ask me a campus question instead!"

    with st.chat_message("assistant"):
        st.markdown(response)
    st.session_state.messages.append({"role": "assistant", "content": response})