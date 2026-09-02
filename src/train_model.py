import pandas as pd
from pathlib import Path
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline


project_folder = Path(__file__).resolve().parent.parent
csv_file = project_folder / "data" / "sample_emails.csv"

df = pd.read_csv(csv_file)

df["email_text"] = df["subject"] + " " + df["preview"]

model = Pipeline([
    ("tfidf", TfidfVectorizer(stop_words="english")),
    ("classifier", MultinomialNB())
])

model.fit(df["email_text"], df["label"])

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