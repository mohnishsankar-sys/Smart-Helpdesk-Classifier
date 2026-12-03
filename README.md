# Smart Helpdesk Ticket Classifier

An introductory NLP/ML project that classifies college/company helpdesk tickets into a category and priority.

## Features
- Creates a synthetic 1,000-ticket labeled dataset
- Text classification for category and priority
- Compares Logistic Regression and Multinomial Naive Bayes
- TF-IDF vectorization
- Evaluation: accuracy, precision, recall, F1, confusion matrix
- Streamlit classifier, analytics dashboard and model evaluation pages
- Simple category-based suggested replies

## Categories
IT Support, Fees & Accounts, Academics, Administration, Student Portal

## Priorities
Low, Medium, High

## Setup
Use Python 3.9+ (recommended 3.10–3.12).

```bash
python -m venv .venv
```
Activate:
- Windows: `.venv\\Scripts\\activate`
- macOS/Linux: `source .venv/bin/activate`

Install:
```bash
pip install -r requirements.txt
```

Generate data:
```bash
python generate_dataset.py
```

Train and compare:
```bash
python train.py
```

Run web app:
```bash
streamlit run app.py
```

## Files generated
- `dataset/tickets.csv`: sample training dataset
- `models/category_model.pkl`: best category model
- `models/priority_model.pkl`: best priority model
- `models/metrics.json`: model comparison scores
- `ticket_log.csv`: submitted tickets

## Note
The generated dataset is synthetic and intended for a college project demonstration. Model results on synthetic data may be optimistic and do not represent real helpdesk performance. For a stronger project, replace or supplement it with a real, anonymized dataset and manually review labels.
