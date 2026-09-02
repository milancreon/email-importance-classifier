import csv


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


with open("data/sample_emails.csv", mode="r", newline="", encoding="utf-8") as file:
    reader = csv.DictReader(file)

    for row in reader:
        subject = row["subject"]
        preview = row["preview"]
        prediction = classify_email(subject, preview)

        print(f"Subject: {subject}")
        print(f"Prediction: {prediction}")
        print("-" * 40)