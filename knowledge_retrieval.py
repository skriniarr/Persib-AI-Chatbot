
import pandas as pd
import re
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

class KnowledgeRetrieval:

    def __init__(self, file_database="database_persib.xlsx"):
        self.df = pd.read_excel(file_database, sheet_name="berita")
        self.df = self.df.dropna(subset=["judul", "konten"]).copy()
        self.df["judul"] = self.df["judul"].astype(str)
        self.df["konten"] = self.df["konten"].astype(str)
        self.df["url"] = self.df["url"].fillna("").astype(str)
        self.df["tanggal"] = pd.to_datetime(
            self.df["tanggal"], errors="coerce"
        )

        self.df_pemain = pd.read_excel(
            file_database, sheet_name="pemain"
        ).fillna("")

        self.df["teks_judul"] = self.df["judul"].apply(self.preprocessing)
        self.df["teks_konten"] = self.df["konten"].apply(self.preprocessing)

        self.vectorizer_judul = TfidfVectorizer(
            ngram_range=(1, 2),
            max_features=10000,
            sublinear_tf=True
        )

        self.vectorizer_konten = TfidfVectorizer(
            ngram_range=(1, 2),
            max_features=20000,
            sublinear_tf=True
        )

        self.matrix_judul = self.vectorizer_judul.fit_transform(
            self.df["teks_judul"]
        )

        self.matrix_konten = self.vectorizer_konten.fit_transform(
            self.df["teks_konten"]
        )

        self.tanggal_terbaru = self.df["tanggal"].max()

    def preprocessing(self, teks):
        teks = str(teks).lower()
        teks = re.sub(r"[^a-zA-Z0-9\s]", " ", teks)
        teks = re.sub(r"\s+", " ", teks).strip()
        return teks

    def cari_artikel(self, pertanyaan, jumlah=3, batas_skor=0.03):
        pertanyaan_bersih = self.preprocessing(pertanyaan)

        vektor_judul = self.vectorizer_judul.transform(
            [pertanyaan_bersih]
        )

        vektor_konten = self.vectorizer_konten.transform(
            [pertanyaan_bersih]
        )

        skor_judul = cosine_similarity(
            vektor_judul, self.matrix_judul
        ).flatten()

        skor_konten = cosine_similarity(
            vektor_konten, self.matrix_konten
        ).flatten()

        skor = (skor_judul * 0.55) + (skor_konten * 0.45)

        selisih_hari = (
            self.tanggal_terbaru - self.df["tanggal"]
        ).dt.days.fillna(3650).clip(lower=0)

        faktor_waktu = 0.70 + (
            0.30 * (1 - selisih_hari / 3650).clip(0, 1)
        )

        skor = skor * faktor_waktu.to_numpy()

        kata_pertanyaan = set(pertanyaan_bersih.split())

        for indeks, artikel in self.df.iterrows():
            kata_judul = set(artikel["teks_judul"].split())
            kecocokan = kata_pertanyaan.intersection(kata_judul)

            if kecocokan:
                skor[indeks] *= 1 + min(
                    len(kecocokan) * 0.05, 0.20
                )

        indeks_teratas = skor.argsort()[::-1]
        hasil = []

        for indeks in indeks_teratas:
            nilai = float(skor[indeks])

            if nilai < batas_skor:
                continue

            artikel = self.df.iloc[indeks]

            hasil.append({
                "judul": artikel["judul"],
                "tanggal": artikel["tanggal"],
                "konten": artikel["konten"],
                "url": artikel["url"],
                "skor": nilai
            })

            if len(hasil) >= jumlah:
                break

        return hasil

    def cari_pemain_dipinjamkan(self, posisi=None):
        pemain = self.df_pemain.copy()

        pemain["status"] = pemain["status"].astype(str)
        pemain["klub_pinjaman"] = pemain["klub_pinjaman"].astype(str)

        dipinjamkan = pemain[
            pemain["status"].str.contains(
                "pinjam", case=False, na=False
            )
            | (pemain["klub_pinjaman"].str.strip() != "")
        ].copy()

        if posisi:
            dipinjamkan = dipinjamkan[
                dipinjamkan["posisi"].astype(str).str.upper() == posisi.upper()
            ]

        hasil = []

        for _, row in dipinjamkan.iterrows():
            hasil.append({
                "nama": row["nama"],
                "posisi": row["posisi"],
                "klub_pinjaman": row["klub_pinjaman"]
            })

        return hasil
