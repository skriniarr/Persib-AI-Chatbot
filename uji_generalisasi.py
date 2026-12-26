
import joblib

model = joblib.load("model_persib_ml.pkl")

pertanyaan = [
    ("Pagi Bobotoh!", "sapaan"),
    ("Bisa jelaskan identitas klub kebanggaan Bandung?", "profil_klub"),
    ("Bagaimana awal mula berdirinya Maung Bandung?", "sejarah"),
    ("Di mana kandang utama Persib?", "stadion"),
    ("Apa sebutan lain untuk Maung Bandung?", "julukan"),
    ("Siapa kelompok pendukung setia Persib?", "suporter"),
    ("Gelar apa saja yang pernah diraih Persib?", "prestasi"),
    ("Siapa saja yang memperkuat skuad Persib?", "pemain"),
    ("Siapa sosok yang menangani tim saat ini?", "pelatih"),
    ("Makasih banyak, Bob!", "terima_kasih"),
    ("Sampai ketemu lagi, Bob!", "penutup"),
    ("Persib berkompetisi di ajang apa?", "kompetisi"),
    ("Bagaimana jalannya laga terakhir Persib?", "pertandingan"),
    ("Apakah Persib sedang mencari pemain anyar?", "transfer"),
    ("Bagaimana catatan performa tim musim ini?", "statistik"),
    ("Siapa rival terberat Persib?", "rivalitas"),
    ("Siapa mantan pemain yang paling ikonik?", "pemain_legenda"),
    ("Apakah Persib punya pembinaan pemain junior?", "akademi"),
    ("Apa perbedaan pemain inti dan pemain legenda Persib?", "pemain_legenda"),
    ("Siapa pemain yang baru bergabung dengan klub?", "transfer")
]

print("PENGUJIAN CONFIDENCE BASIC ML")
print("=" * 60)

for i, (teks, target) in enumerate(pertanyaan, 1):
    prediksi = model.predict([teks])[0]
    skor = model.decision_function([teks])[0]
    confidence = max(skor)

    print(f"\n{i}. {teks}")
    print(f"Target       : {target}")
    print(f"Prediksi     : {prediksi}")
    print(f"Skor tertinggi: {confidence:.4f}")
    print(f"Status       : {'BENAR' if prediksi == target else 'SALAH'}")

print("\n" + "=" * 60)
print("PENGUJIAN SELESAI")
