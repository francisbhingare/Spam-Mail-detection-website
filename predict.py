import os
import pickle
import string
import numpy as np
from preprocessing import preprocess_text

# Paths
MODEL_PATH = "model.pkl"
VECTORIZER_PATH = "vectorizer.pkl"

# Global variables for loaded model/vectorizer
model = None
vectorizer = None
feature_names = None
feature_weights = {}

# Common fallback spam keywords just in case
COMMON_SPAM_WORDS = {
    'free', 'winner', 'win', 'won', 'prize', 'cash', 'urgent', 'claim',
    'nokia', 'txt', 'call', 'reply', 'text', 'mobile', 'claim', 'award',
    'guaranteed', 'customer', 'service', 'urgent', 'apply', 'now', 'offer',
    'limited', 'gift', 'selected', 'urgent', 'congrats', 'congratulations'
}

def load_model_and_vectorizer():
    """Loads the serialized model and vectorizer if they are not already loaded."""
    global model, vectorizer, feature_names, feature_weights
    
    if model is not None and vectorizer is not None:
        return
        
    if not os.path.exists(MODEL_PATH) or not os.path.exists(VECTORIZER_PATH):
        raise FileNotFoundError("Model or Vectorizer files not found. Please run train_model.py first.")
        
    with open(MODEL_PATH, 'rb') as f:
        model = pickle.load(f)
        
    with open(VECTORIZER_PATH, 'rb') as f:
        vectorizer = pickle.load(f)
        
    feature_names = vectorizer.get_feature_names_out()
    
    # Try to extract feature weights from the model to use for explanation
    try:
        # Check if it's SVM (with a linear kernel)
        if hasattr(model, "coef_"):
            # model.coef_ is a sparse matrix of shape (1, n_features) for binary classification
            weights = model.coef_.toarray()[0]
        # Check if it's Naive Bayes
        elif hasattr(model, "feature_log_prob_"):
            # Difference in log probabilities: log(P(w|spam)) - log(P(w|ham))
            weights = model.feature_log_prob_[1] - model.feature_log_prob_[0]
        else:
            weights = np.zeros(len(feature_names))
            
        # Map feature names to weights
        feature_weights = {word: float(weight) for word, weight in zip(feature_names, weights)}
    except Exception as e:
        print(f"Warning: Could not extract model weights for explanations: {e}")
        feature_weights = {}

def explain_text(original_text):
    """
    Analyzes the input text and highlights spammy words.
    Returns:
      - highlighted_text (HTML string with <mark> tags around spam keywords)
      - found_keywords (list of unique spam keywords found)
    """
    load_model_and_vectorizer()
    
    # Split text into words/tokens keeping punctuation separated (so we can rebuild it exactly)
    # A simple token-splitter that keeps whitespace and punctuation
    import re
    words_and_seps = re.split(r'(\W+)', original_text)
    
    highlighted_pieces = []
    found_keywords = set()
    
    for item in words_and_seps:
        # Check if the item is a word (contains alphanumeric)
        if re.match(r'\w+', item):
            word_lower = item.lower()
            # Clean and preprocess a single word to check with our model vocabulary
            preprocessed_word = preprocess_text(word_lower)
            
            is_spammy = False
            # Check model weights
            if preprocessed_word in feature_weights:
                # If weight is positive, it contributes towards the "spam" prediction
                # Threshold of 0.1 to avoid highlighting words that are only slightly spammy
                if feature_weights[preprocessed_word] > 0.1:
                    is_spammy = True
            
            # Check fallback common spam words
            if word_lower in COMMON_SPAM_WORDS or preprocessed_word in COMMON_SPAM_WORDS:
                is_spammy = True
                
            if is_spammy:
                highlighted_pieces.append(f'<mark class="spam-highlight">{item}</mark>')
                found_keywords.add(item.strip(string.punctuation).upper())
            else:
                highlighted_pieces.append(item)
        else:
            # Punctuation/whitespace
            highlighted_pieces.append(item)
            
    highlighted_html = "".join(highlighted_pieces)
    return highlighted_html, sorted(list(found_keywords))

def predict_email(text):
    """
    Predicts whether the given email text is spam or not.
    Returns a dictionary with prediction details.
    """
    load_model_and_vectorizer()
    
    # Preprocess the input text
    cleaned_text = preprocess_text(text)
    
    # Transform text to TF-IDF features
    features = vectorizer.transform([cleaned_text])
    
    # Predict class (0 = ham, 1 = spam)
    prediction_class = int(model.predict(features)[0])
    
    # Predict probabilities (if supported)
    if hasattr(model, "predict_proba"):
        probabilities = model.predict_proba(features)[0]
        confidence = float(probabilities[prediction_class])
    else:
        # Fallback to decision function for SVM if probability was not enabled
        if hasattr(model, "decision_function"):
            decision_score = model.decision_function(features)[0]
            # Convert decision score to a pseudo-probability
            confidence = float(1 / (1 + np.exp(-abs(decision_score))))
        else:
            confidence = 1.0
            
    label = "Spam" if prediction_class == 1 else "Not Spam"
    confidence_percent = round(confidence * 100, 1)
    
    # Get explanation (highlighted text and key terms)
    highlighted_html, spam_keywords = explain_text(text)
    
    return {
        "prediction": label,
        "confidence": confidence_percent,
        "highlighted_text": highlighted_html,
        "spam_keywords": spam_keywords
    }

# Quick test
if __name__ == "__main__":
    test_email = "URGENT! You have won a 1-week FREE membership to our prize club. Call 09061701461 now! Claim your cash prize today!"
    print("Testing prediction on sample email:")
    print("-" * 50)
    result = predict_email(test_email)
    print("Prediction:", result["prediction"])
    print("Confidence:", result["confidence"], "%")
    print("Keywords:", result["spam_keywords"])
    print("Highlighted:", result["highlighted_text"])
