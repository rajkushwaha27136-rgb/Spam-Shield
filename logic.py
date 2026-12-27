import io
import re
import urllib.request
import zipfile

import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import precision_score, recall_score
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB

URL = "https://archive.ics.uci.edu/static/public/228/sms+spam+collection.zip"
SIGNS = {"Contains a link": r"https?://|www\.", "Mentions money or prizes": r"[$£₹]|prize|cash|won|free",
         "Pushes urgency": r"urgent|now|expire|immediately|claim"}


def load():
    raw = urllib.request.urlopen(URL, timeout=60).read()
    with zipfile.ZipFile(io.BytesIO(raw)) as z:
        lines = z.read("SMSSpamCollection").decode("utf-8").splitlines()
    return pd.DataFrame([x.split("\t", 1) for x in lines if "\t" in x], columns=["label", "text"])


def train(df):
    a, b, c, d = train_test_split(df.text, df.label == "spam", test_size=0.2, random_state=42, stratify=df.label)
    vec = TfidfVectorizer(stop_words="english")
    model = MultinomialNB(alpha=0.1).fit(vec.fit_transform(a), c)
    pred = model.predict(vec.transform(b))
    return vec, model, (precision_score(d, pred), recall_score(d, pred))


def explain(vec, model, text):
    x = vec.transform([text])
    prob = model.predict_proba(x)[0, 1]
    pull = model.feature_log_prob_[1] - model.feature_log_prob_[0]
    words = vec.get_feature_names_out()
    top = sorted(((words[i], x[0, i] * pull[i]) for i in x.indices), key=lambda t: -t[1])
    signs = [k for k, p in SIGNS.items() if re.search(p, text, re.I)]
    return prob, [w for w, s in top if s > 0][:6], signs
