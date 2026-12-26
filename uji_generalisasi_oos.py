
import joblib

model = joblib.load("model_oos.pkl")

pertanyaan = [
    "Halo Bob, apa kabar?",
    "Ceritakan sejarah berdirinya Maung Bandung.",
    "Siapa pemain Persib yang bermain sebagai striker?",
    "Apa julukan klub Persib Bandung?",
    "Di mana Persib memainkan pertandingan kandang?",
    "Bagaimana perkembangan akademi Persib?",
    "Siapa pemain legenda Manchester United?",
    "Bagaimana sejarah klub Inter Milan?",
    "Siapa presiden Indonesia saat ini?",
    "Bagaimana cara membuat program Python?",
    "Apa ibu kota negara Kanada?",
    "Berapa hasil 15 dikali 12?",
    "Bagaimana cara memasak rendang?",
    "Apa itu artificial intelligence?",
    "Siapa pelatih Liverpool sekarang?",
    "Apa prestasi Persib Bandung di Liga Indonesia?",
    "Bagaimana sejarah Stadion Siliwangi?",
    "Apa jadwal pertandingan Juventus?",
    "Siapa pencipta Microsoft?",
    "Bagaimana cara menghitung standar deviasi?"
]

hasil = model.predict(pertanyaan)
probabilitas = model.predict_proba(pertanyaan)

print("PENGUJIAN GENERALISASI DETEKSI TOPIK")
print("=" * 60)

for i, teks in enumerate(pertanyaan):
    indeks = list(model.classes_).index(hasil[i])
    skor = probabilitas[i][indeks]

    print(f"\n{i + 1}. {teks}")
    print("Prediksi:", hasil[i])
    print(f"Probabilitas prediksi: {skor:.4f}")
