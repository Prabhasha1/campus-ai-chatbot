import pandas as pd
import json
import os

# Define the directory where your project is
PROJECT_DIR = r'C:\Users\GTC\campus-ai-chatbot'

def bulk_convert_csvs():
    all_intents = []
    
    # Get a list of all CSV files in the folder
    csv_files = [f for f in os.listdir(PROJECT_DIR) if f.endswith('.csv')]
    print(f"Found {len(csv_files)} CSV files in {PROJECT_DIR}")

    for file_name in csv_files:
        file_path = os.path.join(PROJECT_DIR, file_name)
        try:
            # Load the CSV
            df = pd.read_csv(file_path)
            
            # Clean column names (strip spaces and capitalize)
            df.columns = df.columns.str.strip().str.capitalize()

            # Verify if this CSV is a Chatbot Training file
            required_cols = ['Tag', 'Pattern', 'Response']
            if not all(col in df.columns for col in required_cols):
                print(f"⏩ Skipping '{file_name}': It's not a chatbot training file (missing Tag/Pattern/Response).")
                continue

            print(f"✅ Processing '{file_name}'...")

            # Group the data by Tag
            for tag, group in df.groupby('Tag'):
                all_intents.append({
                    "tag": str(tag),
                    "patterns": group['Pattern'].dropna().unique().tolist(),
                    "responses": group['Response'].dropna().unique().tolist()
                })

        except Exception as e:
            print(f"❌ Error reading {file_name}: {e}")

    # Save everything to one JSON file for your model
    if all_intents:
        output_path = os.path.join(PROJECT_DIR, 'intents.json')
        with open(output_path, 'w', encoding='utf-8') as f:
            json.dump({"intents": all_intents}, f, indent=4)
        print(f"\n🚀 SUCCESS! Combined data saved to '{output_path}'")
        print("Now you can run: python train.py")
    else:
        print("\n⚠️ No valid chatbot CSV files were found to convert.")

if __name__ == "__main__":
    bulk_convert_csvs()