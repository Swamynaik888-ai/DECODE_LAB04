import joblib
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.svm import LinearSVC
from sklearn.pipeline import Pipeline
from sklearn.metrics import accuracy_score, classification_report

class TextClassifier:
    def __init__(self, use_svm=True):
        """
        Initializes the TF-IDF vectorizer and the classifier.
        """
        self.vectorizer = TfidfVectorizer()
        if use_svm:
            # LinearSVC is generally very effective for text classification
            self.classifier = LinearSVC(random_state=42, dual=False)
        else:
            from sklearn.naive_bayes import MultinomialNB
            self.classifier = MultinomialNB()
            
        self.pipeline = Pipeline([
            ('tfidf', self.vectorizer),
            ('clf', self.classifier)
        ])

    def train(self, X_train, y_train):
        """Trains the text classifier."""
        self.pipeline.fit(X_train, y_train)

    def evaluate(self, X_test, y_test):
        """Evaluates the classifier and prints metrics."""
        y_pred = self.pipeline.predict(X_test)
        acc = accuracy_score(y_test, y_pred)
        report = classification_report(y_test, y_pred)
        return acc, report

    def predict(self, texts):
        """Predicts the categories of new text."""
        return self.pipeline.predict(texts)

    def save_model(self, filepath):
        """Saves the pipeline to disk."""
        joblib.dump(self.pipeline, filepath)

    def load_model(self, filepath):
        """Loads the pipeline from disk."""
        self.pipeline = joblib.load(filepath)
