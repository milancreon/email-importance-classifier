import pandas as pd
from pathlib import Path
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report
from sklearn.pipeline import Pipeline


project_folder = Path(__file__).resolve().parent.parent
csv_file = project_folder / "data" / "sample_emails.csv"

df = pd.read_csv(csv_file)

df["email_text"] = df["subject"] + " " + df["preview"]

model = Pipeline([
    ("tfidf", TfidfVectorizer(stop_words="english")),
    ("classifier", MultinomialNB())
])

X_train, X_test, y_train, y_test = train_test_split(
    df["email_text"],
    df["label"],
    test_size=0.25,
    random_state=42,
    stratify=df["label"]
)

model.fit(X_train, y_train)

test_predictions = model.predict(X_test)

evaluation_results = pd.DataFrame({
    "email_text": X_test,
    "actual_label": y_test,
    "predicted_label": test_predictions
})

print("\nUnseen-email results:")
print(evaluation_results.to_string(index=False))

print("\nModel evaluation on unseen emails:")
print(
    classification_report(
        y_test,
        test_predictions,
        labels=["Important", "Not Important"],
        zero_division=0
    )
)

test_emails = [
    "Reminder: your internship application is due tomorrow.",
    "Save 30 percent on phone accessories this weekend.",
    "Your professor scheduled an appointment to discuss your grade."
]

predictions = model.predict(test_emails)
probabilities = model.predict_proba(test_emails)

for email, prediction, probability in zip(test_emails, predictions, probabilities):
    confidence = max(probability)

    print(f"Email: {email}")
    print(f"Prediction: {prediction}")
    print(f"Confidence: {confidence:.0%}")
    print("-" * 50)