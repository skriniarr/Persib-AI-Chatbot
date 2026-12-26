import json
import joblib

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.svm import LinearSVC
from sklearn.pipeline import Pipeline

with open("intents_persib.json", "r", encoding="utf-8") as file:
    data = json.load(file)

patterns = []
tags = []

for intent in data["intents"]:
    for pattern in intent["patterns"]:
        patterns.append(pattern)
        tags.append(intent["tag"])

model_ml = Pipeline([
    ("tfidf", TfidfVectorizer(
        lowercase=True,
        ngram_range=(1, 2),
        sublinear_tf=True
    )),
    ("svm", LinearSVC(
        random_state=42,
        max_iter=5000
    ))
])

model_ml.fit(patterns, tags)

joblib.dump(model_ml, "model_persib_ml.pkl")

print("Model LinearSVC berhasil dilatih ulang!")
print("Jumlah data:", len(patterns))