# Inbox Triage: Email Importance Classifier

A beginner machine learning project that labels emails as Important or Not Important for university students. I compared a keyword sorter with a trained model and tested both on emails based on my real inbox. The model did not meet my pass mark, so I would not ship it.

## Problem

Students get class, work, money, and promotional emails in one inbox, so messages that matter are easy to miss. An email counts as Important if it needs timely action, or if it reports a change to the student's own finances, accounts, or academic standing.

## Approach

I started with a keyword sorter as a baseline, then trained a model on 78 made-up emails. It scores how distinctive each word is (TF-IDF), then uses those scores to estimate which label is more likely (Naive Bayes).

Before seeing any scores, I set a pass mark: catch at least 90% of Important emails, sort at least 70% of Not Important emails correctly, and catch at least as many Important emails as the keyword sorter.

## Results

The final test used 28 reworded emails from my real inbox. The model caught 11 of 16 Important emails (69%) and sorted 5 of 12 Not Important emails correctly (42%). The keyword sorter caught 1 of 16 and sorted all 12 Not Important emails correctly.

Overall, the model got 57% right. Marking every email Important would have scored the same.

## What I learned

The model scored 85% on made-up emails but 57% on real ones, so my training data did not reflect a real inbox. Labeling my own emails also showed that I care about orders and deliveries, which my definition did not cover.

## Next step

I would train on more real emails, then test on a new set the model has not seen. After that, I would try adding the sender.

## Limitations

The data is small and labeled by one person. The project does not connect to a real inbox or move, delete, or label any email. I built it with an AI assistant as a mentor, which helped write the code and sample emails.

## Run it

These commands are for Windows PowerShell.

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python src\compare_models.py final_emails.csv
```