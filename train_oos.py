
import json
import joblib

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

with open("dataset_deteksi_topik.json", "r", encoding="utf-8") as file:
    data = json.load(file)["data"]

teks = [item["text"] for item in data]
label = [item["label"] for item in data]

X_train, X_test, y_train, y_test = train_test_split(
    teks,
    label,
    test_size=0.2,
    random_state=42,
    stratify=label
)

model = Pipeline([
    ("tfidf", TfidfVectorizer(
        lowercase=True,
        ngram_range=(1, 2),
        sublinear_tf=True
    )),
    ("classifier", LogisticRegression(
        max_iter=1000,
        class_weight="balanced",
        random_state=42
    ))
])

model.fit(X_train, y_train)

prediksi = model.predict(X_test)

print("EVALUASI MODEL DETEKSI TOPIK")
print("=" * 45)
print("Data training:", len(X_train))
print("Data testing:", len(X_test))
print("Akurasi:", accuracy_score(y_test, prediksi))

print("\nClassification Report:")
print(classification_report(y_test, prediksi, zero_division=0))

print("Confusion Matrix:")
print(confusion_matrix(y_test, prediksi))

print("\nPERTANYAAN YANG SALAH DIPREDIKSI")
print("=" * 45)

jumlah_salah = 0

for pertanyaan, aktual, hasil in zip(X_test, y_test, prediksi):
    if aktual != hasil:
        jumlah_salah += 1
        print("Pertanyaan:", pertanyaan)
        print("Label sebenarnya:", aktual)
        print("Prediksi model:", hasil)
        print("-" * 45)

print("\nTotal prediksi salah:", jumlah_salah)

joblib.dump(model, "model_oos.pkl")

print("\nModel berhasil disimpan sebagai model_oos.pkl")
