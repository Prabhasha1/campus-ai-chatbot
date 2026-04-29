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
import random
import json
import torch
import os
from dotenv import load_dotenv
from groq import Groq
from model import NeuralNet
from nltk_utils import bag_of_words, tokenize

load_dotenv()
print(os.getenv('GROQ_API_KEY'))
client = Groq(api_key=os.getenv("GROQ_API_KEY"))

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
data = torch.load("data.pth")
with open('intents.json', 'r') as f:
    intents = json.load(f)

model = NeuralNet(data["input_size"], data["hidden_size"], data["output_size"]).to(device)
model.load_state_dict(data["model_state"])
model.eval()

def get_response(msg):
    sentence = tokenize(msg)
    X = bag_of_words(sentence, data["all_words"])
    X = torch.from_numpy(X.reshape(1, X.shape[0])).to(device)

    output = model(X)
    _, predicted = torch.max(output, dim=1)
    tag = data["tags"][predicted.item()]
    probs = torch.softmax(output, dim=1)
    prob = probs[0][predicted.item()]

    if prob.item() > 0.85:
        for intent in intents["intents"]:
            if tag == intent["tag"]:
                return random.choice(intent['responses'])
    
    # Fallback to Groq
    try:
        completion = client.chat.completions.create(
            model="llama3-8b-8192",
            messages=[{"role": "user", "content": msg}]
        )
        return completion.choices[0].message.content
    except:
        return "Local AI unsure and Cloud API failed."

if __name__ == "__main__":
    while True:
        sentence = input("You: ")
        if sentence == "quit": break
        print(f"Bot: {get_response(sentence)}")