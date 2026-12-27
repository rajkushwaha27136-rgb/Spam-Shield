# Spam Shield: Explainable SMS Detector

Flags spam messages and shows which words drove the decision. Trains on the UCI SMS Spam Collection (CC BY 4.0).

## Features
- TF-IDF with Naive Bayes
- Words that pushed towards spam
- Warning signs: links, money, urgency
- Held-out accuracy shown in the app

## Run locally
```bash
python -m venv .venv
.venv\Scripts\activate      # macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
streamlit run app.py
```

## Deploy (Streamlit Community Cloud)
Push this folder to a GitHub repository, open share.streamlit.io, create an app, pick the repository and set the main file to `app.py`.

## Files
- `app.py`: user interface
- `logic.py`: core processing

## Limitations
Trained on English SMS messages from before 2013. A safe result does not prove a message is safe.
