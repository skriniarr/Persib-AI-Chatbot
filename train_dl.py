
import json
import pickle
import numpy as np
import tensorflow as tf

from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split
from tensorflow.keras.preprocessing.text import Tokenizer
from tensorflow.keras.preprocessing.sequence import pad_sequences
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Embedding, GlobalAveragePooling1D, Dense, Dropout

with open("intents_persib.json", "r", encoding="utf-8") as file:
    data = json.load(file)

patterns = []
tags = []

for intent in data["intents"]:
    for pattern in intent["patterns"]:
        patterns.append(pattern)
        tags.append(intent["tag"])

tokenizer = Tokenizer(oov_token="<OOV>")
tokenizer.fit_on_texts(patterns)

sequences = tokenizer.texts_to_sequences(patterns)
max_length = max(len(sequence) for sequence in sequences)

X = pad_sequences(sequences, maxlen=max_length, padding="post")

label_encoder = LabelEncoder()
y = label_encoder.fit_transform(tags)

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

model = Sequential([
    Embedding(
        input_dim=len(tokenizer.word_index) + 1,
        output_dim=64,
        input_length=max_length
    ),
    GlobalAveragePooling1D(),
    Dense(64, activation="relu"),
    Dropout(0.3),
    Dense(len(label_encoder.classes_), activation="softmax")
])

model.compile(
    optimizer="adam",
    loss="sparse_categorical_crossentropy",
    metrics=["accuracy"]
)

history = model.fit(
    X_train,
    y_train,
    epochs=100,
    batch_size=8,
    validation_split=0.2,
    verbose=1
)

loss, accuracy = model.evaluate(X_test, y_test, verbose=0)

model.save("model_persib_dl.keras")

with open("tokenizer_persib.pkl", "wb") as file:
    pickle.dump(tokenizer, file)

with open("label_encoder_persib.pkl", "wb") as file:
    pickle.dump(label_encoder, file)

with open("config_persib.json", "w", encoding="utf-8") as file:
    json.dump({"max_length": int(max_length)}, file)

print("Training Deep Learning selesai!")
print("Jumlah data:", len(patterns))
print("Jumlah intent:", len(label_encoder.classes_))
print("Akurasi testing:", accuracy)
print("Loss testing:", loss)
