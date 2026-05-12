import os
import json
import joblib
import numpy as np
from sklearn.datasets import fetch_20newsgroups
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.metrics import accuracy_score, classification_report

CATEGORIES = [
    'sci.med',
    'sci.space',
    'sci.electronics',
    'sci.crypt',
    'comp.graphics',
    'comp.sys.ibm.pc.hardware',
    'rec.sport.hockey',
    'talk.politics.misc',
]

def load_data(subset):
    return fetch_20newsgroups(
        subset=subset,
        categories=CATEGORIES,
        remove=('headers', 'footers', 'quotes'),
        shuffle=True,
        random_state=42,
    )

def clean_text(text):
    return text.lower()

def main():
    print("Loading dataset...")
    train_data = load_data('train')
    test_data = load_data('test')

    X_train = [clean_text(t) for t in train_data.data]
    y_train = train_data.target
    X_test = [clean_text(t) for t in test_data.data]
    y_test = test_data.target

    print(f"Training samples: {len(X_train)}")
    print(f"Test samples:     {len(X_test)}")

    pipeline = Pipeline([
        ('tfidf', TfidfVectorizer(max_features=50000, ngram_range=(1, 2))),
        ('clf',   LogisticRegression(max_iter=1000, C=5, solver='lbfgs')),
    ])

    print("\nTraining model...")
    pipeline.fit(X_train, y_train)

    train_preds = pipeline.predict(X_train)
    test_preds  = pipeline.predict(X_test)

    train_acc = accuracy_score(y_train, train_preds)
    test_acc  = accuracy_score(y_test,  test_preds)

    print(f"\nTraining accuracy: {train_acc:.4f}")
    print(f"Test accuracy:     {test_acc:.4f}")

    print("\nClassification Report (test set):")
    print(classification_report(
        y_test, test_preds,
        target_names=train_data.target_names,
    ))

    os.makedirs('model', exist_ok=True)
    joblib.dump(pipeline, 'model/classifier.pkl')
    with open('model/categories.json', 'w') as f:
        json.dump(train_data.target_names, f, indent=2)

    print("Model saved to model/classifier.pkl")
    print("Categories saved to model/categories.json")

    sample_text = (
        "NASA engineers are planning a new mission to Mars to study "
        "the planet's atmosphere and geology using advanced robotics."
    )
    pred_label = train_data.target_names[pipeline.predict([clean_text(sample_text)])[0]]
    proba = pipeline.predict_proba([clean_text(sample_text)])[0]
    confidence = np.max(proba)

    print(f'\nSample prediction')
    print(f"  Text:       \"{sample_text[:80]}...\"")
    print(f"  Predicted:  {pred_label}")
    print(f"  Confidence: {confidence:.4f}")

if __name__ == '__main__':
    main()
