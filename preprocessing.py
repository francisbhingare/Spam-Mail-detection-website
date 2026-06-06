import string
import nltk
from nltk.tokenize import word_tokenize
from nltk.corpus import stopwords
from nltk.stem import PorterStemmer, WordNetLemmatizer

# Initialize NLTK stemmer and lemmatizer
stemmer = PorterStemmer()
lemmatizer = WordNetLemmatizer()

def preprocess_text(text, return_steps=False):
    """
    Preprocesses the input text for NLP and ML models.
    Steps:
    1. Lowercase conversion
    2. Punctuation removal
    3. Tokenization
    4. Stopword removal
    5. Stemming
    6. Lemmatization
    
    If return_steps is True, returns a dictionary of the intermediate results.
    Otherwise, returns the final preprocessed text as a space-separated string.
    """
    steps = {}
    
    # 1. Lowercase conversion
    lowercase_text = text.lower()
    steps['lowercase'] = lowercase_text
    
    # 2. Punctuation removal
    # We remove punctuation by replacing punctuation characters with empty strings
    translator = str.maketrans('', '', string.punctuation)
    no_punctuation = lowercase_text.translate(translator)
    steps['no_punctuation'] = no_punctuation
    
    # 3. Tokenization
    tokens = word_tokenize(no_punctuation)
    steps['tokens'] = tokens
    
    # 4. Stopword removal
    stop_words = set(stopwords.words('english'))
    filtered_tokens = [word for word in tokens if word not in stop_words]
    steps['filtered_tokens'] = filtered_tokens
    
    # 5. Stemming
    stemmed_tokens = [stemmer.stem(word) for word in filtered_tokens]
    steps['stemmed_tokens'] = stemmed_tokens
    
    # 6. Lemmatization
    lemmatized_tokens = [lemmatizer.lemmatize(word) for word in stemmed_tokens]
    steps['lemmatized_tokens'] = lemmatized_tokens
    
    # Reconstruct the preprocessed text into a single string
    final_text = " ".join(lemmatized_tokens)
    steps['final_text'] = final_text
    
    if return_steps:
        return steps
    return final_text

# Quick test if run directly
if __name__ == "__main__":
    test_text = "WINNER! You have won a FREE gift card! Click here to claim your prize."
    print("Original Text:", test_text)
    print("\nPreprocessing Steps:")
    result_steps = preprocess_text(test_text, return_steps=True)
    for step, value in result_steps.items():
        print(f"[{step}]: {value}")
