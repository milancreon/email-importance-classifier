import csv
from pathlib import Path


def classify_email(subject, preview):
    text = f"{subject} {preview}".lower()

    important_keywords = [
        "deadline",
        "due",
        "interview",
        "security",
        "payment",
        "required",
        "professor",
        "assignment",
        "exam",
        "appointment"
    ]

    for keyword in important_keywords:
        if keyword in text:
            return "Important"

    return "Not Important"


def main():
    project_folder = Path(__file__).resolve().parent.parent
    csv_file = project_folder / "data" / "sample_emails.csv"

    with open(csv_file, mode="r", newline="", encoding="utf-8") as file:
        reader = csv.DictReader(file)

        for row in reader:
            subject = row["subject"]
            preview = row["preview"]
            prediction = classify_email(subject, preview)

            print(f"Subject: {subject}")
            print(f"Prediction: {prediction}")
            print("-" * 40)


if __name__ == "__main__":
    main()