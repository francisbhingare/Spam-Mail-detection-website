import os
import json
import csv
from datetime import datetime
from flask import Flask, render_template, request, jsonify
from predict import predict_email

app = Flask(__name__)

HISTORY_FILE = "history.csv"
STATS_FILE = "model_stats.json"

def get_model_stats():
    """Reads model training statistics from the JSON file."""
    if os.path.exists(STATS_FILE):
        try:
            with open(STATS_FILE, "r") as f:
                return json.load(f)
        except Exception as e:
            print(f"Error reading stats: {e}")
    return {}

def save_to_history(text, prediction, confidence):
    """Saves a prediction entry to the history.csv file."""
    file_exists = os.path.exists(HISTORY_FILE)
    
    # Clean text to a short snippet (first 60 characters, remove newlines)
    snippet = text.strip().replace("\n", " ").replace("\r", "")
    if len(snippet) > 60:
        snippet = snippet[:57] + "..."
        
    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    
    try:
        with open(HISTORY_FILE, mode="a", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            if not file_exists:
                # Write header if file is new
                writer.writerow(["Timestamp", "Email Snippet", "Prediction", "Confidence"])
            writer.writerow([timestamp, snippet, prediction, f"{confidence}%"])
    except Exception as e:
        print(f"Error saving history: {e}")

def load_history(limit=10):
    """Loads the last N predictions from history.csv."""
    history = []
    if not os.path.exists(HISTORY_FILE):
        return history
        
    try:
        with open(HISTORY_FILE, mode="r", encoding="utf-8") as f:
            reader = csv.reader(f)
            header = next(reader, None) # skip header
            if header:
                rows = list(reader)
                # Return the last 'limit' rows, reversed so newest is first
                for row in reversed(rows[-limit:]):
                    if len(row) == 4:
                        history.append({
                            "timestamp": row[0],
                            "snippet": row[1],
                            "prediction": row[2],
                            "confidence": row[3]
                        })
    except Exception as e:
        print(f"Error loading history: {e}")
    return history

@app.route("/")
def home():
    """Renders the main page with model stats and history."""
    stats = get_model_stats()
    history = load_history()
    return render_template("index.html", stats=stats, history=history)

@app.route("/predict", methods=["POST"])
def predict():
    """Handles prediction requests from the frontend."""
    data = request.get_json()
    if not data or "text" not in data:
        return jsonify({"error": "No text provided"}), 400
        
    email_text = data["text"]
    if not email_text.strip():
        return jsonify({"error": "Empty text provided"}), 400
        
    # Perform prediction
    result = predict_email(email_text)
    
    # Save to CSV history
    save_to_history(email_text, result["prediction"], result["confidence"])
    
    return jsonify(result)

@app.route("/clear_history", methods=["POST"])
def clear_history():
    """Deletes the history file to clear previous predictions."""
    try:
        if os.path.exists(HISTORY_FILE):
            os.remove(HISTORY_FILE)
        return jsonify({"status": "success", "message": "History cleared successfully"})
    except Exception as e:
        return jsonify({"status": "error", "message": str(e)}), 500

if __name__ == "__main__":
    # Run the server on port 5000 in debug mode
    print("Starting Flask server on http://127.0.0.1:5000...")
    app.run(debug=True, port=5000)
