import os
import json
import urllib.request
import zipfile
import ssl
import pickle
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix
from preprocessing import preprocess_text

# Paths
DATASET_DIR = "dataset"
DATASET_PATH = os.path.join(DATASET_DIR, "SMSSpamCollection")
MODEL_PATH = "model.pkl"
VECTORIZER_PATH = "vectorizer.pkl"
STATS_PATH = "model_stats.json"

def download_dataset():
    """Downloads and extracts the SMS Spam Collection dataset."""
    if os.path.exists(DATASET_PATH):
        print("Dataset already exists.")
        return

    os.makedirs(DATASET_DIR, exist_ok=True)
    
    # URL for the raw TSV dataset (mirror)
    tsv_url = "https://raw.githubusercontent.com/justmarkham/DAT8/master/data/sms.tsv"
    # Fallback zip URL from UCI
    zip_url = "https://archive.ics.uci.edu/ml/machine-learning-databases/00228/smsspamcollection.zip"
    
    # Bypass SSL verification if needed (due to system certificate issues)
    ssl_context = ssl._create_unverified_context()
    
    print("Attempting to download dataset from GitHub...")
    try:
        req = urllib.request.Request(
            tsv_url, 
            headers={'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64)'}
        )
        with urllib.request.urlopen(req, context=ssl_context) as response, open(DATASET_PATH, 'wb') as out_file:
            out_file.write(response.read())
        print("Successfully downloaded dataset.")
        return
    except Exception as e:
        print(f"Failed to download from GitHub: {e}")
        print("Attempting to download zip from UCI Repository...")
        
    try:
        zip_path = os.path.join(DATASET_DIR, "smsspamcollection.zip")
        req = urllib.request.Request(
            zip_url, 
            headers={'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64)'}
        )
        with urllib.request.urlopen(req, context=ssl_context) as response, open(zip_path, 'wb') as out_file:
            out_file.write(response.read())
            
        with zipfile.ZipFile(zip_path, 'r') as zip_ref:
            zip_ref.extractall(DATASET_DIR)
            
        # The zip contains SMSSpamCollection, but might need renaming
        extracted_files = os.listdir(DATASET_DIR)
        for f in extracted_files:
            if f.lower() == 'smsspamcollection':
                os.rename(os.path.join(DATASET_DIR, f), DATASET_PATH)
                break
                
        # Clean up zip
        if os.path.exists(zip_path):
            os.remove(zip_path)
            
        print("Successfully downloaded and extracted dataset.")
    except Exception as e:
        print(f"Error downloading dataset: {e}")
        raise RuntimeError("Could not download the SMS Spam Collection dataset. Please place the 'SMSSpamCollection' file manually inside the 'dataset' directory.")

def main():
    # 1. Download dataset if not exists
    download_dataset()
    
    # 2. Load dataset
    print("Loading dataset...")
    # The dataset is tab-separated: first col is label (ham/spam), second is message
    df = pd.read_csv(DATASET_PATH, sep='\t', header=None, names=['label', 'message'])
    
    print(f"Dataset Loaded. Total records: {len(df)}")
    print("Label distribution:")
    print(df['label'].value_counts())
    
    # 3. Clean/Preprocess data
    print("Preprocessing text data (this may take a moment)...")
    df['clean_message'] = df['message'].apply(lambda x: preprocess_text(str(x)))
    
    # 4. Split data into train & test
    # Convert labels to binary (spam = 1, ham = 0)
    df['target'] = df['label'].map({'spam': 1, 'ham': 0})
    
    X_train, X_test, y_train, y_test = train_test_split(
        df['clean_message'], 
        df['target'], 
        test_size=0.2, 
        random_state=42,
        stratify=df['target']
    )
    
    # 5. Feature extraction using TF-IDF
    print("Extracting TF-IDF features...")
    vectorizer = TfidfVectorizer(max_features=5000, ngram_range=(1, 2))
    X_train_tfidf = vectorizer.fit_transform(X_train)
    X_test_tfidf = vectorizer.transform(X_test)
    
    # Save vectorizer
    with open(VECTORIZER_PATH, 'wb') as f:
        pickle.dump(vectorizer, f)
    print(f"TF-IDF Vectorizer saved to {VECTORIZER_PATH}")
    
    # 6. Train Models
    print("\n--- Training Multinomial Naive Bayes ---")
    nb_model = MultinomialNB()
    nb_model.fit(X_train_tfidf, y_train)
    
    print("--- Training Support Vector Machine ---")
    # Using linear kernel with probability=True for confidence scoring
    svm_model = SVC(kernel='linear', probability=True, random_state=42)
    svm_model.fit(X_train_tfidf, y_train)
    
    # 7. Evaluate Models
    models_evaluation = {}
    
    for name, model in [("Naive Bayes", nb_model), ("SVM", svm_model)]:
        y_pred = model.predict(X_test_tfidf)
        
        acc = accuracy_score(y_test, y_pred)
        prec = precision_score(y_test, y_pred, pos_label=1)
        rec = recall_score(y_test, y_pred, pos_label=1)
        f1 = f1_score(y_test, y_pred, pos_label=1)
        cm = confusion_matrix(y_test, y_pred)
        
        print(f"\n[{name} Evaluation]")
        print(f"Accuracy:  {acc:.4f}")
        print(f"Precision: {prec:.4f}")
        print(f"Recall:    {rec:.4f}")
        print(f"F1 Score:  {f1:.4f}")
        print("Confusion Matrix:")
        print(cm)
        
        models_evaluation[name] = {
            "accuracy": round(acc, 4),
            "precision": round(prec, 4),
            "recall": round(rec, 4),
            "f1_score": round(f1, 4),
            "confusion_matrix": cm.tolist()
        }
        
    # 8. Automatically choose the better model (based on F1 Score)
    nb_f1 = models_evaluation["Naive Bayes"]["f1_score"]
    svm_f1 = models_evaluation["SVM"]["f1_score"]
    
    if svm_f1 >= nb_f1:
        best_model_name = "SVM"
        best_model = svm_model
    else:
        best_model_name = "Naive Bayes"
        best_model = nb_model
        
    print(f"\nSelected best model: {best_model_name} (F1 Score: {models_evaluation[best_model_name]['f1_score']:.4f})")
    
    # Save the selected model
    with open(MODEL_PATH, 'wb') as f:
        pickle.dump(best_model, f)
    print(f"Best model ({best_model_name}) saved to {MODEL_PATH}")
    
    # Save stats for the web application
    stats = {
        "dataset_size": len(df),
        "spam_count": int(df['target'].sum()),
        "ham_count": int(len(df) - df['target'].sum()),
        "best_model": best_model_name,
        "evaluations": models_evaluation
    }
    
    with open(STATS_PATH, 'w') as f:
        json.dump(stats, f, indent=4)
    print(f"Model statistics saved to {STATS_PATH}")

if __name__ == "__main__":
    main()
