import json
import numpy as np

from sklearn.model_selection import train_test_split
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

X_train, X_test, y_train, y_test = train_test_split(
    patterns,
    tags,
    test_size=0.2,
    random_state=42,
    stratify=tags
)

model = Pipeline([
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

model.fit(X_train, y_train)

pertanyaan_oos = [
    "Siapa presiden Indonesia sekarang?",
    "Bagaimana cara memasak nasi goreng?",
    "Apa ibu kota Jepang?",
    "Bagaimana cara membuat website?",
    "Siapa pencipta lagu Indonesia Raya?",
    "Berapa hasil 25 dikali 4?",
    "Apa manfaat olahraga bagi tubuh?",
    "Rekomendasikan film horor yang bagus.",
    "Bagaimana cara mengatasi laptop lemot?",
    "Apa pengertian kecerdasan buatan?",
    "Siapa pemain terbaik Real Madrid?",
    "Bagaimana sejarah Manchester United?",
    "Apa jadwal pertandingan Barcelona?",
    "Bagaimana cara belajar bahasa Inggris?",
    "Apa itu machine learning?"
]

skor = model.decision_function(pertanyaan_oos)
skor_maksimum = np.max(skor, axis=1)

print("HASIL PENGUJIAN OUT-OF-SCOPE")
print("=" * 55)

for teks, nilai in zip(pertanyaan_oos, skor_maksimum):
    print(f"{teks}")
    print(f"Skor: {nilai:.4f}\n")

print("=" * 55)
print("SIMULASI THRESHOLD")

for batas in [-0.3, -0.1, 0.0, 0.1, 0.2, 0.3]:
    diterima = np.sum(skor_maksimum >= batas)
    ditolak = np.sum(skor_maksimum < batas)

    print(f"\nThreshold: {batas}")
    print(f"Diterima sebagai topik Persib: {diterima}")
    print(f"Ditolak sebagai OOS: {ditolak}")