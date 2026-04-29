import json
from datetime import datetime

def log_interaction(user_query, bot_response):
    log_entry = {
        "timestamp": str(datetime.now()),
        "query": user_query,
        "response": bot_response
    }
    with open("interaction_logs.json", "a") as f:
        f.write(json.dumps(log_entry) + "\n")