# import random
# import torch
# from model import NeuralNet
# from nltk_utils import bag_of_words, tokenize

# # Load trained data
# FILE = "data.pth"
# data = torch.load(FILE)

# model = NeuralNet(data["input_size"], data["hidden_size"], data["output_size"])
# model.load_state_dict(data["model_state"])
# model.eval()

# def get_response(msg):
#     sentence = tokenize(msg)
#     X = bag_of_words(sentence, data["all_words"])
#     X = X.reshape(1, X.shape[0])
#     X = torch.from_numpy(X)

#     output = model(X)
#     _, predicted = torch.max(output, dim=1)
#     tag = data["tags"][predicted.item()]

#     probs = torch.softmax(output, dim=1)
#     prob = probs[0][predicted.item()]

#     # Hybrid check: use local model if confidence is high 
#     if prob.item() > 0.75:
#         for intent in data["intents"]["intents"]:
#             if tag == intent["tag"]:
#                 return random.choice(intent['responses'])
    
#     # Fallback to API logic here 
#     return "I am not sure, but let me check that for you..."





######################################################################################################################################################################################
# import random
# import json
# import torch
# import os
# from dotenv import load_dotenv
# from groq import Groq
# from model import NeuralNet
# from nltk_utils import bag_of_words, tokenize

# # 1. Load Environment Variables
# load_dotenv()
# api_key = os.getenv("GROQ_API_KEY")

# # 2. Initialize Groq Client
# if api_key:
#     client = Groq(api_key=api_key)
# else:
#     print("WARNING: GROQ_API_KEY not found in .env file. Cloud fallback will not work.")
#     client = None

# # 3. Setup Device and Local Model
# device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

# try:
#     data = torch.load("data.pth")
#     with open('intents.json', 'r') as f:
#         intents = json.load(f)

#     model = NeuralNet(data["input_size"], data["hidden_size"], data["output_size"]).to(device)
#     model.load_state_dict(data["model_state"])
#     model.eval()
# except FileNotFoundError:
#     print("Error: data.pth or intents.json not found. Please train the model first.")
#     exit()

# def get_response(msg):
#     # Process local NLP
#     sentence = tokenize(msg)
#     X = bag_of_words(sentence, data["all_words"])
#     X = torch.from_numpy(X.reshape(1, X.shape[0])).to(device)

#     output = model(X)
#     _, predicted = torch.max(output, dim=1)
#     tag = data["tags"][predicted.item()]
    
#     # Calculate probability (Week 8 theory)
#     probs = torch.softmax(output, dim=1)
#     prob = probs[0][predicted.item()]

#     # If Local AI is confident (> 85%), use intents.json
#     if prob.item() > 0.85:
#         for intent in intents["intents"]:
#             if tag == intent["tag"]:
#                 return random.choice(intent['responses'])
    
#     # FALLBACK: If local AI is unsure, use Groq Cloud AI
#     if client:
#         try:
#             completion = client.chat.completions.create(
#                 model="llama3-8b-8192",
#                 messages=[
#                     {"role": "system", "content": "You are a helpful assistant for a university campus."},
#                     {"role": "user", "content": msg}
#                 ]
#             )
#             return completion.choices[0].message.content
#         except Exception as e:
#             return f"Cloud API error: {str(e)}"
    
#     return "I'm not sure about that, and I couldn't reach the cloud. Can you try rephrasing?"

# if __name__ == "__main__":
#     print("Hybrid Chatbot Initialized! Type 'quit' to exit.")
#     while True:
#         sentence = input("You: ")
#         if sentence.lower() == "quit":
#             break
#         print(f"Bot: {get_response(sentence)}")

import os
import json
import time
from datetime import datetime
from dotenv import load_dotenv
from groq import Groq

# ==========================================================
# CONFIGURATION & SETUP
# ==========================================================
load_dotenv()
GROQ_API_KEY = os.getenv("GROQ_API_KEY")

class EsoftChatbot:
    def __init__(self):
        self.client = self._authenticate()
        self.intents = self._load_data()
        self.history = []  # Memory for conversation context
        self.log_file = "chat_logs.txt"

    def _authenticate(self):
        """Verify API credentials."""
        if not GROQ_API_KEY:
            print("[ERROR] GROQ_API_KEY not found in .env file.")
            exit(1)
        return Groq(api_key=GROQ_API_KEY)

    def _load_data(self):
        """Load local ESOFT campus knowledge."""
        try:
            with open('intents.json', 'r') as f:
                data = json.load(f)
                return json.dumps(data)
        except FileNotFoundError:
            return "General ESOFT Metro Campus Information"

    def _log_conversation(self, user_input, bot_response):
        """Save chat logs for project documentation."""
        timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        with open(self.log_file, "a") as f:
            f.write(f"[{timestamp}] User: {user_input}\n")
            f.write(f"[{timestamp}] Bot: {bot_response}\n\n")

    def get_ai_response(self, user_msg):
        """Get response using Llama-3.3 with context injection."""
        try:
            # Update history (keep last 5 messages for memory)
            self.history.append({"role": "user", "content": user_msg})
            if len(self.history) > 10: self.history = self.history[-10:]

            # Construct system prompt
            system_prompt = {
                "role": "system",
                "content": (
                    "You are the official ESOFT Metro Campus AI Assistant. "
                    f"Refer to this campus data: {self.intents}. "
                    "Be polite, professional, and encourage students to visit the campus."
                )
            }

            # API Call
            messages = [system_prompt] + self.history
            completion = self.client.chat.completions.create(
                model="llama-3.3-70b-versatile",
                messages=messages,
                temperature=0.6,
                max_tokens=800
            )

            bot_reply = completion.choices[0].message.content
            self.history.append({"role": "assistant", "content": bot_reply})
            
            # Log the data
            self._log_conversation(user_msg, bot_reply)
            return bot_reply

        except Exception as e:
            return f"System Error: {str(e)}"

# ==========================================================
# MAIN EXECUTION LOOP
# ==========================================================
def run_cli():
    bot = EsoftChatbot()
    
    print("\n" + "="*50)
    print("      ESOFT METRO CAMPUS - AI BOT v2.0")
    print("      System: ONLINE | Memory: ENABLED")
    print("="*50)
    print("Type 'quit' to exit or 'clear' to reset memory.\n")

    while True:
        user_input = input("Student: ").strip()

        if user_input.lower() == 'quit':
            print("Bot: Thank you for visiting ESOFT. Have a great day!")
            break
        
        if user_input.lower() == 'clear':
            bot.history = []
            print("Bot: Memory cleared. How can I help you from scratch?")
            continue

        if not user_input:
            continue

        # Artificial processing delay to feel more 'human'
        print("Bot is thinking...", end="\r")
        response = bot.get_ai_response(user_input)
        
        print(f"Assistant: {response}\n")

if __name__ == "__main__":
    run_cli()