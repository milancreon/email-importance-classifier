import sys
import pandas as pd
from pathlib import Path
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline

from email_sorter import classify_email


# Use the file named in the command, or test_emails.csv if none is given.
test_file = sys.argv[1] if len(sys.argv) > 1 else "test_emails.csv"

data_folder = Path(__file__).resolve().parent.parent / "data"
train = pd.read_csv(data_folder / "sample_emails.csv")
test = pd.read_csv(data_folder / test_file)

# Train only on the sample emails, never on the test emails.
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


def recall(sorter, label):
    rows = test[test["label"] == label]
    return (rows[sorter] == label).mean()


print(f"Test file: {test_file} ({len(test)} emails)")
print(test["label"].value_counts().to_string())
print()

for sorter in ["keyword", "ml"]:
    important = recall(sorter, "Important")
    not_important = recall(sorter, "Not Important")
    print(f"{sorter}: Important {important:.0%}, Not Important {not_important:.0%}")

print("\nEmails at least one sorter got wrong:")
mistakes = test[(test["keyword"] != test["label"]) | (test["ml"] != test["label"])]
print(mistakes[["subject", "label", "keyword", "ml"]].to_string(index=False))

passed = (
    recall("ml", "Important") >= 0.90
    and recall("ml", "Important") >= recall("keyword", "Important")
    and recall("ml", "Not Important") >= 0.70
)
print(f"\nML model result: {'PASS' if passed else 'FAIL'}")