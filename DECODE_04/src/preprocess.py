import string
import nltk
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer
from nltk.tokenize import word_tokenize

def download_nltk_resources():
    """Downloads necessary NLTK data sets."""
    tokenizers = ['punkt', 'punkt_tab']
    for res in tokenizers:
        try:
            nltk.data.find(f'tokenizers/{res}')
        except LookupError:
            nltk.download(res, quiet=True)
    
    corpora = ['stopwords', 'wordnet', 'movie_reviews']
    for res in corpora:
        try:
            nltk.data.find(f'corpora/{res}')
        except LookupError:
            nltk.download(res, quiet=True)

class TextPreprocessor:
    def __init__(self):
        download_nltk_resources()
        self.stop_words = set(stopwords.words('english'))
        self.lemmatizer = WordNetLemmatizer()
        self.punctuation = set(string.punctuation)

    def preprocess(self, text):
        """
        Preprocesses text by:
        1. Converting to lowercase.
        2. Tokenizing.
        3. Removing punctuation and stop words.
        4. Lemmatizing.
        """
        # Lowercase
        text = text.lower()
        
        # Tokenization
        tokens = word_tokenize(text)
        
        # Remove punctuation and stop words, then lemmatize
        cleaned_tokens = []
        for token in tokens:
            if token not in self.punctuation and token not in self.stop_words:
                lemmatized = self.lemmatizer.lemmatize(token)
                cleaned_tokens.append(lemmatized)
                
        # Return as a single string for Vectorizer
        return ' '.join(cleaned_tokens)
