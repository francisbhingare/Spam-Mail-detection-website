# Spam Email Detector Using Machine Learning

A complete, end-to-end Machine Learning project to classify SMS and email messages as **Spam** or **Not Spam (Ham)**. This project is built using Python, Flask, Scikit-learn, and NLTK, featuring a clean, responsive single-page web interface for real-time predictions, explanations, and model comparison.

---

## 🚀 Key Features

1. **Full NLP Preprocessing Pipeline**: Implements lowercasing, punctuation removal, NLTK tokenization, NLTK stopword removal, Porter stemming, WordNet lemmatization, and TF-IDF vectorization.
2. **Model Training & Comparison**: Trains both **Multinomial Naive Bayes** and **Support Vector Machine (SVM)** on the *SMS Spam Collection Dataset*. It automatically evaluates them, logs metrics, and selects the model with the highest F1-score to run the app.
3. **Real-time Prediction**: Classifies user-provided text instantly with a calculated confidence score.
4. **Explainable AI (XAI)**: Highlights the specific keywords in the input text that contributed most to the "Spam" classification, using model coefficients.
5. **Prediction History**: Logs past classifications in a local CSV file (`history.csv`) and displays the most recent ones.
6. **Academic-Ready**: Clean, highly-commented code, perfect for a college project submission or viva presentation.

---

## 📂 Project Structure

```
SpamDetector/
├── app.py                  # Flask web server, handles routes and history
├── train_model.py          # Downloads dataset, preprocesses, trains/evaluates models & saves best
├── predict.py              # Loads saved model/vectorizer, runs prediction & highlights spam keywords
├── preprocessing.py        # Contains the text preprocessing pipeline (NLTK & string)
├── model.pkl               # Serialized best-performing ML model (generated after training)
├── vectorizer.pkl          # Serialized TF-IDF vectorizer (generated after training)
├── model_stats.json        # Evaluation metrics for both models (generated after training)
├── history.csv             # CSV file containing past prediction logs (generated on first prediction)
├── dataset/
│   └── SMSSpamCollection   # Local copy of the SMS Spam Collection dataset (auto-downloaded)
├── templates/
│   └── index.html          # HTML template for the web interface
├── static/
│   └── style.css           # Clean CSS styling for the interface
└── requirements.txt        # Python package dependencies
```

---

## 🛠️ Installation & Setup

Ensure you have **Python 3.8+** installed.

### 1. Set Up a Virtual Environment (Recommended)
Open a terminal in the project directory and run:
```bash
# Create virtual environment
python -m venv .venv

# Activate virtual environment
# On Windows (cmd):
.venv\Scripts\activate
# On Windows (PowerShell):
.venv\Scripts\Activate.ps1
# On macOS/Linux:
source .venv/bin/activate
```

*Note: If you have `uv` installed, you can simply run `uv venv` to create the virtual environment.*

### 2. Install Dependencies
Install the required libraries:
```bash
pip install -r requirements.txt
```
*Note: If using `uv`, run `uv pip install -r requirements.txt --system-certs`.*

### 3. Download NLTK Resources
To ensure NLTK tokenizers and word databases are available, run:
```bash
python -c "import nltk, ssl; ssl._create_default_https_context = ssl._create_unverified_context; nltk.download('punkt'); nltk.download('punkt_tab'); nltk.download('stopwords'); nltk.download('wordnet'); nltk.download('omw-1.4')"
```

---

## 🏋️ Model Training & Evaluation

Before running the web app, you must train the machine learning models. The training script will also download the **SMS Spam Collection** dataset automatically if it is not found.

Run the following command:
```bash
python train_model.py
```

### What `train_model.py` does:
1. Downloads the dataset and saves it to `dataset/SMSSpamCollection`.
2. Applies the text preprocessing pipeline from `preprocessing.py` to the entire dataset.
3. Splits the data into 80% Training and 20% Testing sets.
4. Fits a `TfidfVectorizer` (TF-IDF features) on the training text.
5. Trains a **Multinomial Naive Bayes** classifier and a **Support Vector Machine (SVM)** classifier.
6. Evaluates both models on the test set and prints their **Accuracy, Precision, Recall, F1-Score, and Confusion Matrix**.
7. Compares the F1-scores and saves the best model to `model.pkl` and the vectorizer to `vectorizer.pkl`.
8. Stores the evaluation metrics in `model_stats.json` to display them on the web interface.

---

## 🖥️ Running the Web App

Once the model has been trained, start the Flask web server:

```bash
python app.py
```

Open your browser and navigate to:
```
http://127.0.0.1:5000
```

---

## 🧠 Machine Learning Concepts Explained

### 1. Data Preprocessing Pipeline
* **Lowercasing**: Ensures words like "Free" and "free" are treated identically.
* **Punctuation Removal**: Punctuation doesn't add value in identifying spam. E.g., "Winner!!!" becomes "Winner".
* **Tokenization**: Splits sentences into individual words/tokens.
* **Stopword Removal**: Removes common, non-informative words like "the", "is", "at", "which".
* **Stemming**: Reduces words to their base form (e.g., "winner", "winning" -> "win").
* **Lemmatization**: Groups inflected forms of a word so they can be analyzed as a single item (e.g., "better" -> "good").

### 2. TF-IDF Vectorization
**TF-IDF (Term Frequency-Inverse Document Frequency)** measures how important a word is to a document in a collection. It increases proportionally to the number of times a word appears in a document, offset by the frequency of the word in the entire corpus. This helps down-weight common words and emphasize rare/predictive words.

### 3. Classifiers
* **Multinomial Naive Bayes**: A probabilistic classifier based on Bayes' Theorem. It is highly efficient and performs exceptionally well on text classification (bag-of-words/TF-IDF representation).
* **Support Vector Machine (SVM)**: A non-probabilistic binary linear classifier that finds a hyperplane maximizing the margin between the spam and ham classes. It is very effective in high-dimensional spaces like text representation.

---

## 📝 Author
Developed as a College Machine Learning Project.
