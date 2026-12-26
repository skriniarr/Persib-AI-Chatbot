
import json
import pickle
import numpy as np
import tensorflow as tf

from sklearn.model_selection import train_test_split
from tensorflow.keras.preprocessing.sequence import pad_sequences

with open("intents_persib.json", "r", encoding="utf-8") as file:
    data = json.load(file)

patterns = []
tags = []

for intent in data["intents"]:
    for pattern in intent["patterns"]:
        patterns.append(pattern)
        tags.append(intent["tag"])

with open("tokenizer_persib.pkl", "rb") as file:
    tokenizer = pickle.load(file)

with open("label_encoder_persib.pkl", "rb") as file:
    label_encoder = pickle.load(file)

with open("config_persib.json", "r", encoding="utf-8") as file:
    config = json.load(file)

model = tf.keras.models.load_model("model_persib_dl.keras")

sequences = tokenizer.texts_to_sequences(patterns)
X = pad_sequences(sequences, maxlen=config["max_length"], padding="post")
y = label_encoder.transform(tags)

_, X_test, _, y_test, _, text_test = train_test_split(
    X,
    y,
    patterns,
    test_size=0.2,
    random_state=42,
    stratify=y
)

predictions = model.predict(X_test, verbose=0)
y_pred = np.argmax(predictions, axis=1)

for text, actual, predicted in zip(text_test, y_test, y_pred):
    if actual != predicted:
        print("Pertanyaan:", text)
        print("Seharusnya:", label_encoder.inverse_transform([actual])[0])
        print("Diprediksi:", label_encoder.inverse_transform([predicted])[0])
        print("-" * 50)
