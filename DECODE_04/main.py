import os
import random
from src.preprocess import TextPreprocessor
from src.classifier import TextClassifier
import nltk
from nltk.corpus import movie_reviews

def load_data():
    """Loads the NLTK movie_reviews dataset."""
    print("Loading dataset...")
    documents = [(list(movie_reviews.words(fileid)), category)
                 for category in movie_reviews.categories()
                 for fileid in movie_reviews.fileids(category)]
    
    random.seed(42)
    random.shuffle(documents)
    
    # Reconstruct text from words for our preprocessor
    X = [" ".join(words) for words, category in documents]
    y = [category for words, category in documents]
    
    return X, y

def main():
    print("--- NLP Text Classification Project ---")
    
    # 1. Initialize preprocessor
    print("\nInitializing Preprocessor (Downloading NLTK resources if needed)...")
    preprocessor = TextPreprocessor()
    
    # 2. Load data
    X_raw, y = load_data()
    print(f"Total reviews loaded: {len(X_raw)}")
    
    # 3. Preprocess data
    print("Preprocessing text (Tokenization, Stop-word removal, Lemmatization)...")
    X_processed = [preprocessor.preprocess(text) for text in X_raw]
    
    # 4. Split data (80% train, 20% test)
    split_index = int(len(X_processed) * 0.8)
    X_train, X_test = X_processed[:split_index], X_processed[split_index:]
    y_train, y_test = y[:split_index], y[split_index:]
    
    # 5. Initialize and Train the Model
    print("\nTraining the TF-IDF + SVM Classifier...")
    model = TextClassifier(use_svm=True)
    model.train(X_train, y_train)
    
    # 6. Evaluate the Model
    print("\nEvaluating Model...")
    acc, report = model.evaluate(X_test, y_test)
    print(f"Accuracy: {acc:.4f}")
    print("\nClassification Report:")
    print(report)
    
    # Save the model
    os.makedirs('models', exist_ok=True)
    model_path = 'models/text_classifier.pkl'
    model.save_model(model_path)
    print(f"Model saved to {model_path}")
    
    # 7. Test on Unseen Reviews
    print("\n--- Testing on Unseen Human Text ---")
    sample_reviews = [
        "This product is absolutely amazing! It works perfectly and I am very happy with my purchase.",
        "Terrible experience. The quality is very poor and it broke on the first day. Would not recommend.",
        "It's okay, not the best but it gets the job done for the price.",
        "I loved the design and the build quality is top notch. Excellent!"
    ]
    
    for review in sample_reviews:
        # We must preprocess the unseen text exactly as we did the training text
        processed_review = preprocessor.preprocess(review)
        prediction = model.predict([processed_review])[0]
        print(f"Review: '{review}'")
        print(f"-> Predicted Category: {prediction.upper()}\n")

if __name__ == "__main__":
    main()
