# NLP Text Classification Pipeline

A machine learning pipeline to mathematically categorize unstructured human text (like product or movie reviews) into Positive or Negative categories.

## Overview
This project processes raw text using NLTK and trains a Support Vector Machine (LinearSVC) using TF-IDF vectorization. The end-to-end pipeline includes strict text pre-processing (tokenization, stop-word removal, lemmatization) before making predictions. 

By default, the model is trained and evaluated on NLTK's `movie_reviews` dataset containing 2000 documents.

## Requirements
* Python 3
* `scikit-learn`
* `nltk`
* `pandas`
* `joblib`

Install dependencies using:
```bash
pip install -r requirements.txt
```

## Project Structure
* `src/preprocess.py`: Contains the `TextPreprocessor` class that downloads necessary NLTK corpora and cleans raw text (lowercase, remove punctuation/stopwords, and lemmatize).
* `src/classifier.py`: Contains the `TextClassifier` class defining the machine learning pipeline (TF-IDF Vectorizer + SVM) and functions to train, evaluate, save, and load the model.
* `main.py`: The entry point script that orchestrates data loading, preprocessing, training, evaluating, and testing on sample human texts.
* `models/`: The directory where the trained model pipeline (`text_classifier.pkl`) is saved automatically for future production use.

## How to Run
Run the main script to start the pipeline. This will automatically download the required dataset, train the model, report evaluation metrics, and perform predictions on unseen sample texts.

```bash
python main.py
```

## Expected Results
You should see a training accuracy of approximately `84.5%`. The script will output predictions on unstructured test reviews like so:

```
--- Testing on Unseen Human Text ---
Review: 'This product is absolutely amazing! It works perfectly and I am very happy with my purchase.'
-> Predicted Category: POS

Review: 'Terrible experience. The quality is very poor and it broke on the first day. Would not recommend.'
-> Predicted Category: NEG
```
