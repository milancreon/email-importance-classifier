import pandas as pd
from pathlib import Path
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline

from email_sorter import classify_email


data_folder = Path(__file__).resolve().parent.parent / "data"
train = pd.read_csv(data_folder / "sample_emails.csv")
test = pd.read_csv(data_folder / "test_emails.csv")

# Train only on the sample emails, never on the locked test emails.
model = Pipeline([
    ("tfidf", TfidfVectorizer(stop_words="english")),
    ("classifier", MultinomialNB())
])
model.fit(train["subject"] + " " + train["preview"], train["label"])

# Both sorters label the same test emails.
test["keyword"] = [
    classify_email(subject, preview)
    for subject, preview in zip(test["subject"], test["preview"])
]
test["ml"] = model.predict(test["subject"] + " " + test["preview"])


def count_correct(sorter, label):
    rows = test[test["label"] == label]
    return (rows[sorter] == label).sum()


for sorter in ["keyword", "ml"]:
    important = count_correct(sorter, "Important")
    not_important = count_correct(sorter, "Not Important")
    print(f"{sorter}: Important {important}/10, Not Important {not_important}/10")

print("\nEmails at least one sorter got wrong:")
mistakes = test[(test["keyword"] != test["label"]) | (test["ml"] != test["label"])]
print(mistakes[["subject", "label", "keyword", "ml"]].to_string(index=False))

passed = (
    count_correct("ml", "Important") >= 9
    and count_correct("ml", "Important") >= count_correct("keyword", "Important")
    and count_correct("ml", "Not Important") >= 7
)
print(f"\nML model result: {'PASS' if passed else 'FAIL'}")