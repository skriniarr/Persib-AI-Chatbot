
import json
import pickle
import numpy as np
import tensorflow as tf

from tensorflow.keras.preprocessing.sequence import pad_sequences

model = tf.keras.models.load_model("model_persib_dl.keras")

with open("tokenizer_persib.pkl", "rb") as file:
    tokenizer = pickle.load(file)

with open("label_encoder_persib.pkl", "rb") as file:
    label_encoder = pickle.load(file)

with open("config_persib.json", "r", encoding="utf-8") as file:
    config = json.load(file)

max_length = config["max_length"]

pertanyaan = [
    "Pagi Bobotoh!",
    "Bisa jelaskan identitas klub kebanggaan Bandung?",
    "Bagaimana awal mula berdirinya Maung Bandung?",
    "Di mana kandang utama Persib?",
    "Apa sebutan lain untuk Maung Bandung?",
    "Siapa kelompok pendukung setia Persib?",
    "Gelar apa saja yang pernah diraih Persib?",
    "Siapa saja yang memperkuat skuad Persib?",
    "Siapa sosok yang menangani tim saat ini?",
    "Makasih banyak, Bob!",
    "Sampai ketemu lagi, Bob!",
    "Persib berkompetisi di ajang apa?",
    "Bagaimana jalannya laga terakhir Persib?",
    "Apakah Persib sedang mencari pemain anyar?",
    "Bagaimana catatan performa tim musim ini?",
    "Siapa rival terberat Persib?",
    "Siapa mantan pemain yang paling ikonik?",
    "Apakah Persib punya pembinaan pemain junior?",
    "Apa perbedaan pemain inti dan pemain legenda Persib?",
    "Siapa pemain yang baru bergabung dengan klub?"
]

for i, teks in enumerate(pertanyaan, 1):
    sequence = tokenizer.texts_to_sequences([teks])
    padded = pad_sequences(sequence, maxlen=max_length, padding="post")
    prediction = model.predict(padded, verbose=0)
    hasil = label_encoder.inverse_transform([np.argmax(prediction)])[0]

    print(f"{i}. {teks}")
    print(f"   Prediksi: {hasil}")
    print()
