# Persib AI Chatbot

Aplikasi Streamlit berbahasa Indonesia untuk menelusuri arsip Persib Bandung dan menganalisis sentimen komentar Bobotoh. Proyek ini dikembangkan untuk pembelajaran NLP dan tidak mewakili klub.

## Coba aplikasi

Pilih **Jejak juara** dan tanyakan “Siapa pencetak gol leg pertama?” untuk mencoba konteks percakapan. Di **Analisis sentimen**, pilih **Isi contoh** atau tempel komentar dengan satu komentar per baris. Hasilnya bisa disaring dan diunduh sebagai JSON.

Streamlit memuat antarmuka dan bobot model dari `PersibAI.html` melalui `st.iframe`. Analisis berjalan di browser. Tidak diperlukan API key. Klik **Chat baru** untuk menghapus percakapan. Arsip tidak memuat skor langsung.

## Menjalankan di komputer

Gunakan Python 3.12. Dari folder proyek, jalankan kedua perintah berikut.

```bash
python -m pip install -r requirements.txt
python -m streamlit run app.py
```

Untuk menjalankan tanpa server, buka `PersibAI.html` langsung di browser.

## Publikasi di Streamlit Community Cloud

1. Simpan isi folder ini di GitHub. Pastikan `app.py`, `PersibAI.html`, dan `requirements.txt` berada di direktori utama repositori.
2. Masuk ke [Streamlit Community Cloud](https://share.streamlit.io/) dengan akun yang memiliki akses ke repositori tersebut.
3. Pilih **Create app**, lalu pilih sumber dari GitHub. Pilih repositori, cabang `streamlit-nlp`, dan berkas utama `app.py`. Gunakan Python 3.12 di pengaturan lanjutan.
4. Klik **Deploy**. Setelah aplikasi terbuka, coba pertanyaan lanjutan dan contoh analisis. Periksa visibilitas aplikasi sebelum membagikan tautan.

[Panduan resmi Streamlit](https://docs.streamlit.io/deploy/streamlit-community-cloud/deploy-your-app/deploy)

## Pelatihan dan evaluasi

Untuk melatih ulang secara lokal, instal dependensi terpisah dan jalankan skrip berikut.

```bash
python -m pip install -r requirements-training.txt
python latih.py
```

Skrip memperbarui `PersibAI.html`, `prediksi.csv`, dan `evaluasi.txt`. Simpan perubahan berkas tersebut di GitHub agar aplikasi memuat model baru. Alternatifnya, jalankan `PersibAI.ipynb` di Colab. Notebook berisi salinan mandiri dari data dan templat awal.

## Bagaimana agen mengambil keputusan

- Tombol mode dan pola bahasa menentukan tindakan. Mode tanya jawab juga mengenali perintah seperti “Analisis sentimen: Persib hebat!” dan beberapa opini langsung.
- Fungsi `answer()` di template.html mencocokkan pola, musim, dan konteks. Jawaban bersumber dari arsip tertulis dan dilengkapi tautan. Dua belas contoh tersedia di menu Semua topik. Cakupannya terbatas pada identitas klub, sejarah, dan sejumlah musim. Pertanyaan ambigu dapat memicu klarifikasi atau jawaban yang kurang tepat.
- Fungsi `prepare()` dan `classify()` menormalkan teks, termasuk beberapa singkatan, emoji, dan negasi. Misalnya, “gak bagus” menjadi “tidak_bagus”. Model menggunakan TF-IDF untuk satu kata serta pasangan kata dan regresi logistik multikelas. Skor ditampilkan setelah transformasi softmax. Fitur pendukung diurutkan menurut kontribusi positif terhadap skor kelas terpilih sebelum softmax.
- Aplikasi menyimpan musim dan kumpulan komentar terakhir di memori halaman. Kumpulan tersebut dapat disaring dengan perintah seperti “Tampilkan komentar negatif”. Muat ulang atau pilih Chat baru untuk menghapus sesi.

## Data dan penilaian

komentar.csv memuat 216 teks contoh buatan berbahasa Indonesia. Setiap kelas terdiri atas 60 contoh latih dan 12 contoh uji. Pembagian ditetapkan di kolom bagian sebelum pelatihan. Program memeriksa agar teks hasil normalisasi tidak identik di kedua bagian. Kosakata dipelajari hanya dari bagian latih.

Aplikasi menjawab benar pada 33 dari 36 contoh uji (91,67%). Dua prediksi salah dan satu contoh tanpa fitur dihitung sebagai kesalahan. Rincian tiap baris ada di prediksi.csv, sedangkan evaluasi.txt berisi metrik dan matriks kebingungan. Angka ini berlaku untuk tugas klasifikasi sentimen pada data simulasi saja. Pertanyaan sejarah diuji terpisah secara fungsional.

Contoh kesalahan berupa “permainan hari ini keren” yang diberi label netral oleh model. Frasa waktu juga sering muncul dalam teks informatif. Tes pada komentar asli dengan anotasi independen masih diperlukan. Bahasa Sunda, ejaan kreatif, ironi dan opini campuran dapat menurunkan ketepatan.

## Sumber informasi

Tautan rujukan tersedia pada jawaban dan di dalam objek `sources` di `template.html`. Data klasifikasi di `komentar.csv` merupakan contoh sintetis yang disusun untuk proyek ini.
