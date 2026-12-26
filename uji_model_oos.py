
import joblib

model = joblib.load("model_oos.pkl")

pertanyaan = [
    "Halo Bob, apa kabar?",
    "Ceritakan sejarah berdirinya Maung Bandung.",
    "Siapa pemain yang memperkuat Persib?",
    "Di mana Persib memainkan pertandingan kandangnya?",
    "Apa julukan klub kebanggaan warga Bandung?",
    "Siapa saja pendukung fanatik Persib?",
    "Berapa gelar juara yang pernah diperoleh Persib?",
    "Siapa sosok pelatih kepala Maung Bandung?",
    "Bagaimana statistik pertandingan Persib?",
    "Apa perkembangan pemain muda Persib?",
    "Siapa gubernur Jawa Barat sekarang?",
    "Bagaimana cara memasak ayam goreng?",
    "Apa ibu kota Australia?",
    "Siapa pendiri Microsoft?",
    "Bagaimana sejarah klub Juventus?",
    "Apa manfaat belajar pemrograman?",
    "Bagaimana cara membuat laporan keuangan?",
    "Siapa aktor utama film Avengers?",
    "Apa penyebab gempa bumi?",
    "Bagaimana cara menghitung nilai rata-rata?"
]

print("PENGUJIAN MODEL DETEKSI TOPIK")
print("=" * 55)

for i, teks in enumerate(pertanyaan, 1):
    prediksi = model.predict([teks])[0]
    probabilitas = model.predict_proba([teks])[0]
    kelas = model.named_steps["classifier"].classes_
    nilai = dict(zip(kelas, probabilitas))

    print(f"\n{i}. {teks}")
    print(f"Prediksi: {prediksi}")
    print(f"Probabilitas In-Scope: {nilai['in_scope']:.4f}")
    print(f"Probabilitas OOS: {nilai['out_of_scope']:.4f}")

print("\n" + "=" * 55)
print("PENGUJIAN SELESAI")
