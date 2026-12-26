
import streamlit as st
import json
import random
import pickle
import joblib
import numpy as np
import pandas as pd
import os
import re
import unicodedata

from google import genai
from tensorflow.keras.preprocessing.sequence import pad_sequences
from knowledge_retrieval import KnowledgeRetrieval
from persib_data import (
    load_persib_data,
    jawaban_data_persib,
    load_data_pelatih,
    jawaban_pelatih_persib,
    load_data_trofi,
    jawaban_trofi_persib
)

st.set_page_config(
    page_title="Persib AI Chatbot",
    page_icon="⚽",
    layout="wide",
    initial_sidebar_state="expanded"
)

st.markdown("""
<style>
.stApp,[data-testid=stBottom] > div,[data-testid=stHeader]{background:#071228;color:#eff6ff;color-scheme:dark}
[data-testid=stSidebar]{background:#0c1a34;color:#f5f8ff;border-right:1px solid #203551}
[data-testid=stSidebar] p,[data-testid=stChatMessage] p,.stApp label p{color:inherit}
[data-testid=stCaptionContainer]{color:#a3b9d6}
.block-container{max-width:970px;padding-top:4.5rem;padding-bottom:6rem}
.brand{font:900 27px/1.2 system-ui;letter-spacing:-1px;margin-bottom:10px}
.brand span,.hero span{color:#72dfff}
.tag{font:700 11px/1.6 system-ui;letter-spacing:1.8px;color:#91bffb;margin:10px 0 2px}
.hero{position:relative;isolation:isolate;overflow:hidden;background:linear-gradient(115deg,#0c327c,#0956df 68%,#088ddf);border:1px solid #3478e2;border-radius:25px;padding:clamp(23px,4vw,45px);color:#eafaff}
.hero .tag{color:#cbebff;margin:0}
.hero h1{font:850 clamp(30px,4vw,54px)/1.05 system-ui;letter-spacing:-.05em;color:white;padding:18px 0}
.pitch{position:absolute;z-index:-1;right:-75px;top:-26%;width:345px;height:160%;transform:rotate(24deg);border:3px solid #ffffff50;background:linear-gradient(transparent 49.6%,#ffffff50 50%,transparent 50.4%),repeating-linear-gradient(#ffffff09 0 43px,transparent 43px 86px)}
.pitch:before,.pitch:after{content:'';position:absolute;left:50%;transform:translateX(-50%);border:3px solid #ffffff50}
.pitch:before{top:calc(50% - 52px);width:104px;height:104px;border-radius:50%}
.pitch:after{bottom:0;width:65%;height:22%}
.stButton button{background:#102343;border:1px solid #25436c;border-radius:14px;color:#e6f1ff;transition:.18s;justify-content:flex-start;text-align:left;padding:12px 16px}
.stButton button:hover{background:#183864;color:white;border-color:#56cfff;transform:translateY(-2px)}
.stButton button[kind=primary]{background:#1263ef;color:white;justify-content:center}
[data-testid=stColumn] button{min-height:108px}
.stButton strong{color:#79d9ff;font-size:17px}
[data-testid=stChatMessage]{background:#102343;color:#edf6ff;border-radius:6px 20px 20px;padding:18px;max-width:94%;overflow-wrap:anywhere}
[data-testid=stChatMessage]:has([data-testid=stChatMessageAvatarUser]){background:#104db7;margin-left:auto;width:fit-content;border-radius:20px 6px 20px 20px}
[data-baseweb=select]>div{background:#142b4c;color:white;border:1px solid #345988;border-radius:16px}
[data-testid=stChatInput]{background:#fff!important;color-scheme:light;color:#142b4c;border-radius:16px}
[data-testid=stChatInput] div,[data-testid=stChatInput] textarea{background:transparent!important}
[data-testid=stChatInput] textarea{color:#142b4c!important;caret-color:#142b4c;-webkit-text-fill-color:#142b4c}
[data-testid=stChatInput] textarea::placeholder{color:#59687c!important;-webkit-text-fill-color:#59687c;opacity:1}
[data-testid=stChatInput] button{background:#142b4c!important;color:white!important}
[data-testid=stChatInput] button:disabled{background:#e6eaf0!important;color:#586577!important;opacity:1}
[data-testid=stHeader] button,[data-testid=stSidebar] button{color:white}
@media(max-width:700px){.pitch{opacity:.35;right:-190px}.block-container{padding:4rem 1rem 6rem}[data-testid=stColumn] button{min-height:70px}}

/* Keep Streamlit Markdown readable regardless of the selected theme. */
[data-testid="stChatMessage"] [data-testid="stMarkdownContainer"],
[data-testid="stChatMessage"] :is(h1,h2,h3,h4,h5,h6,p,ul,ol,li,strong,b,em,span,blockquote,td,th,summary,code),
[data-testid="stChatMessage"] li::marker {
    color:#f5f9ff !important;
    -webkit-text-fill-color:currentColor !important;
}
[data-testid="stChatMessage"] :is(pre,code,th,td,blockquote,details,summary) {
    background-color:#102343 !important;
}
[data-testid="stChatMessage"] :is(a,a span,a strong) {
    color:#b5f3ff !important;
    text-decoration:underline;
}
</style>
""", unsafe_allow_html=True)


def normalisasi_kolom(kolom):
    teks = str(kolom).strip().lower()
    teks = unicodedata.normalize("NFKD", teks)
    teks = "".join(
        karakter for karakter in teks
        if not unicodedata.combining(karakter)
    )
    teks = re.sub(r"[^a-z0-9]+", "_", teks)
    return teks.strip("_")


def teks_normal(teks):
    teks = str(teks).lower().strip()
    teks = unicodedata.normalize("NFKD", teks)
    teks = "".join(
        karakter for karakter in teks
        if not unicodedata.combining(karakter)
    )
    return teks


def nama_padat(teks):
    return re.sub(r"[^a-z0-9]", "", teks_normal(teks))


def cocok_nama_pemain(pertanyaan, nama, semua_pemain):
    q_normal = teks_normal(pertanyaan)
    nama_normal = teks_normal(nama)

    if not nama_normal:
        return False

    pola_nama = rf"(?<![a-z0-9]){re.escape(nama_normal)}(?![a-z0-9])"

    if re.search(pola_nama, q_normal):
        return True

    q_padat = nama_padat(q_normal)
    nama_padat_value = nama_padat(nama_normal)

    if nama_padat_value and nama_padat_value in q_padat:
        return True

    bagian_nama = nama_normal.split()

    if not bagian_nama:
        return False

    nama_depan = bagian_nama[0]

    if len(nama_depan) < 3:
        return False

    pemain_dengan_nama_depan_sama = [
        item for item in semua_pemain
        if teks_normal(str(item.get("nama") or "")).split()
        and teks_normal(str(item.get("nama") or "")).split()[0] == nama_depan
    ]

    if len(pemain_dengan_nama_depan_sama) == 1:
        pola_depan = rf"(?<![a-z0-9]){re.escape(nama_depan)}(?![a-z0-9])"
        return bool(re.search(pola_depan, q_normal))

    return False


def angka_aman(nilai):
    if nilai is None:
        return 0.0

    if isinstance(nilai, (int, float, np.integer, np.floating)):
        if pd.isna(nilai):
            return 0.0
        return float(nilai)

    teks = str(nilai).strip()

    if teks.lower() in ["", "-", "nan", "none"]:
        return 0.0

    teks = teks.replace(",", ".")
    cocok = re.search(r"-?\d+(?:\.\d+)?", teks)

    if cocok:
        try:
            return float(cocok.group())
        except ValueError:
            return 0.0

    return 0.0


def format_nilai(nilai):
    if nilai is None:
        return "Tidak tersedia"

    if isinstance(nilai, (int, float, np.integer, np.floating)):
        if pd.isna(nilai):
            return "Tidak tersedia"

        if float(nilai).is_integer():
            return str(int(nilai))

        return str(nilai).replace(".", ",")

    teks = str(nilai).strip()

    if teks.lower() in ["", "-", "nan", "none"]:
        return "Tidak tersedia"

    return teks


def format_rupiah(nilai):
    if nilai is None:
        return "Tidak tersedia"

    teks = str(nilai).strip()

    if teks.lower() in ["", "-", "nan", "none"]:
        return "Tidak tersedia"

    teks = teks.replace("\t", "")
    teks = re.sub(r"\s+", " ", teks)

    return teks


@st.cache_resource
def load_resources():
    import tensorflow as tf

    with open("intents_persib.json", "r", encoding="utf-8") as file:
        data = json.load(file)

    knowledge = None

    if os.path.exists("database_persib.xlsx"):
        knowledge = KnowledgeRetrieval("database_persib.xlsx")

    df_pemain = pd.read_excel(
        "data_pemain.xlsx",
        sheet_name="Sheet1"
    )

    df_pemain.columns = [
        normalisasi_kolom(kolom)
        for kolom in df_pemain.columns
    ]

    kolom_wajib = [
        "musim",
        "nama",
        "nomor_punggung",
        "nilai_pasar_rp",
        "posisi",
        "kode_posisi",
        "status",
        "klub_pinjaman",
        "penampilan",
        "menit_bermain",
        "gol",
        "assist",
        "clean_sheet"
    ]

    kolom_hilang = [
        kolom for kolom in kolom_wajib
        if kolom not in df_pemain.columns
    ]

    if kolom_hilang:
        raise ValueError(
            "Kolom data_pemain.xlsx belum sesuai. "
            f"Kolom yang tidak ditemukan: {kolom_hilang}. "
            f"Kolom yang terbaca: {df_pemain.columns.tolist()}"
        )

    df_pemain = df_pemain[kolom_wajib].copy()
    df_pemain = df_pemain.dropna(subset=["nama"])
    df_pemain = df_pemain[
        df_pemain["nama"].astype(str).str.strip() != ""
    ]

    df_pemain = df_pemain.astype(object).where(
        pd.notna(df_pemain),
        None
    )

    musim = (
        str(df_pemain["musim"].iloc[0])
        if not df_pemain.empty
        else "Tidak tersedia"
    )

    data_pemain = {
        "musim": musim,
        "pemain": df_pemain.to_dict("records")
    }

    with open("tokenizer_persib.pkl", "rb") as file:
        tokenizer_dl = pickle.load(file)

    with open("label_encoder_persib.pkl", "rb") as file:
        label_encoder = pickle.load(file)

    with open("config_persib.json", "r", encoding="utf-8") as file:
        config_dl = json.load(file)

    model_ml = joblib.load("model_persib_ml.pkl")
    model_dl = tf.keras.models.load_model("model_persib_dl.keras")
    model_oos = joblib.load("model_oos.pkl")

    return (
        data,
        data_pemain,
        tokenizer_dl,
        label_encoder,
        config_dl,
        model_ml,
        model_dl,
        model_oos,
        knowledge
    )


@st.cache_data
def load_dataset_tambahan():
    return load_persib_data(
        "dataset_persib_maung_dalam_angka.xlsx",
        "dataset_pertandingan_persib.csv"
    )


@st.cache_data
def load_dataset_pelatih():
    return load_data_pelatih("data_pelatih_persib.xlsx")


@st.cache_data
def load_dataset_trofi():
    return load_data_trofi("data_trofi_persib.xlsx")


@st.cache_resource
def load_gemini():
    api_key = st.secrets["GEMINI_API_KEY"]
    return genai.Client(api_key=api_key)


with st.spinner("Sedang memuat model AI Persib..."):
    (
        data,
        data_pemain,
        tokenizer_dl,
        label_encoder,
        config_dl,
        model_ml,
        model_dl,
        model_oos,
        knowledge
    ) = load_resources()

with st.spinner("Sedang memuat dataset statistik dan pertandingan..."):
    df_statistik, df_pertandingan = load_dataset_tambahan()

with st.spinner("Sedang memuat database pelatih Persib..."):
    df_pelatih, df_ringkasan_pelatih = load_dataset_pelatih()

with st.spinner("Sedang memuat database trofi Persib..."):
    df_trofi = load_dataset_trofi()


def cari_jawaban(intent_tag):
    for intent_data in data["intents"]:
        if intent_data["tag"] == intent_tag:
            return random.choice(intent_data["responses"])

    return "Maaf, saya belum memiliki jawaban untuk pertanyaan tersebut."


def jawaban_pemain(pertanyaan):
    semua_pemain = data_pemain["pemain"]
    q = teks_normal(pertanyaan)

    kelompok_posisi = {
        "GK": {
            "nama": "Penjaga Gawang",
            "kata": ["kiper", "penjaga gawang", "goalkeeper", "keeper"]
        },
        "DF": {
            "nama": "Bek",
            "kata": ["bek", "back", "defender", "pemain belakang", "lini belakang"]
        },
        "MF": {
            "nama": "Gelandang",
            "kata": ["gelandang", "midfielder", "pemain tengah", "lini tengah"]
        },
        "FW": {
            "nama": "Penyerang",
            "kata": ["penyerang", "striker", "forward", "pemain depan", "lini depan"]
        }
    }

    def ambil(item, kolom):
        return item.get(kolom)

    def nama_item(item):
        return str(ambil(item, "nama") or "").strip()

    def pemain_aktif(item):
        status = teks_normal(ambil(item, "status") or "aktif")
        return status not in ["dipinjamkan", "dipinjam", "loan"]

    def pemain_pinjam(item):
        return not pemain_aktif(item)

    def angka_pasar(item):
        nilai = str(ambil(item, "nilai_pasar_rp") or "0").lower()
        nilai = nilai.replace(",", ".")
        cocok = re.search(r"\d+(?:\.\d+)?", nilai)
        angka = float(cocok.group()) if cocok else 0.0

        if "milyar" in nilai or "miliar" in nilai:
            angka *= 1000

        return angka

    pemain_ditemukan = [
        item for item in semua_pemain
        if nama_item(item)
        and cocok_nama_pemain(
            pertanyaan,
            nama_item(item),
            semua_pemain
        )
    ]

    pemain_ditemukan.sort(
        key=lambda item: len(nama_item(item)),
        reverse=True
    )

    kata_pinjam = [
        "pinjam",
        "dipinjamkan",
        "dipinjam",
        "peminjaman",
        "klub lain",
        "loan"
    ]

    cari_pinjam = any(kata in q for kata in kata_pinjam)

    kata_nilai_pasar = [
        "nilai pasar",
        "harga pasar",
        "market value",
        "pemain termahal",
        "paling mahal"
    ]

    kata_penampilan = [
        "penampilan",
        "berapa kali bermain",
        "berapa kali tampil",
        "jumlah tampil"
    ]

    kata_menit = [
        "menit bermain",
        "total menit",
        "berapa menit"
    ]

    kata_gol = [
        "gol",
        "mencetak gol",
        "pencetak gol"
    ]

    kata_assist = [
        "assist",
        "asist",
        "umpan gol"
    ]

    kata_clean_sheet = [
        "clean sheet",
        "nirbobol"
    ]

    kata_nomor = [
        "nomor punggung",
        "nomor jersey",
        "nomor kostum"
    ]

    kata_top_scorer = [
        "top scorer",
        "top skor",
        "pencetak gol terbanyak",
        "gol terbanyak",
        "paling banyak mencetak gol"
    ]

    kata_top_assist = [
        "assist terbanyak",
        "asist terbanyak",
        "pemberi assist terbanyak"
    ]

    kata_top_market = [
        "nilai pasar tertinggi",
        "market value tertinggi",
        "pemain termahal",
        "nilai pasar paling tinggi"
    ]

    kata_top_penampilan = [
        "penampilan terbanyak",
        "paling banyak tampil",
        "paling sering bermain"
    ]

    kata_top_menit = [
        "menit bermain terbanyak",
        "menit terbanyak"
    ]

    kata_top_clean_sheet = [
        "clean sheet terbanyak",
        "nirbobol terbanyak"
    ]

    if any(kata in q for kata in kata_top_scorer):
        pemain = [
            item for item in semua_pemain
            if pemain_aktif(item)
        ]

        pemain.sort(
            key=lambda item: angka_aman(ambil(item, "gol")),
            reverse=True
        )

        hasil = [
            "### Top Scorer Persib",
            f"Musim: **{data_pemain['musim']}**",
            ""
        ]

        for item in pemain[:5]:
            hasil.append(
                f"- **{nama_item(item)}**: "
                f"{format_nilai(ambil(item, 'gol'))} gol"
            )

        return "\n".join(hasil)

    if any(kata in q for kata in kata_top_assist):
        pemain = [
            item for item in semua_pemain
            if pemain_aktif(item)
        ]

        pemain.sort(
            key=lambda item: angka_aman(ambil(item, "assist")),
            reverse=True
        )

        hasil = [
            "### Pemain dengan Assist Terbanyak",
            f"Musim: **{data_pemain['musim']}**",
            ""
        ]

        for item in pemain[:5]:
            hasil.append(
                f"- **{nama_item(item)}**: "
                f"{format_nilai(ambil(item, 'assist'))} assist"
            )

        return "\n".join(hasil)

    if any(kata in q for kata in kata_top_market):
        pemain = [
            item for item in semua_pemain
            if pemain_aktif(item)
        ]

        pemain.sort(key=angka_pasar, reverse=True)

        hasil = [
            "### Pemain dengan Nilai Pasar Tertinggi",
            f"Musim: **{data_pemain['musim']}**",
            ""
        ]

        for item in pemain[:5]:
            hasil.append(
                f"- **{nama_item(item)}**: "
                f"Rp {format_rupiah(ambil(item, 'nilai_pasar_rp'))}"
            )

        return "\n".join(hasil)

    if any(kata in q for kata in kata_top_penampilan):
        pemain = [
            item for item in semua_pemain
            if pemain_aktif(item)
        ]

        pemain.sort(
            key=lambda item: angka_aman(ambil(item, "penampilan")),
            reverse=True
        )

        hasil = ["### Pemain dengan Penampilan Terbanyak", ""]

        for item in pemain[:5]:
            hasil.append(
                f"- **{nama_item(item)}**: "
                f"{format_nilai(ambil(item, 'penampilan'))} penampilan"
            )

        return "\n".join(hasil)

    if any(kata in q for kata in kata_top_menit):
        pemain = [
            item for item in semua_pemain
            if pemain_aktif(item)
        ]

        pemain.sort(
            key=lambda item: angka_aman(ambil(item, "menit_bermain")),
            reverse=True
        )

        hasil = ["### Pemain dengan Menit Bermain Terbanyak", ""]

        for item in pemain[:5]:
            hasil.append(
                f"- **{nama_item(item)}**: "
                f"{format_nilai(ambil(item, 'menit_bermain'))} menit"
            )

        return "\n".join(hasil)

    if any(kata in q for kata in kata_top_clean_sheet):
        pemain = [
            item for item in semua_pemain
            if pemain_aktif(item)
            and str(ambil(item, "kode_posisi") or "").upper() == "GK"
        ]

        pemain.sort(
            key=lambda item: angka_aman(ambil(item, "clean_sheet")),
            reverse=True
        )

        hasil = ["### Penjaga Gawang dengan Clean Sheet Terbanyak", ""]

        for item in pemain[:5]:
            hasil.append(
                f"- **{nama_item(item)}**: "
                f"{format_nilai(ambil(item, 'clean_sheet'))} clean sheet"
            )

        return "\n".join(hasil)

    if pemain_ditemukan:
        item = pemain_ditemukan[0]

        nama = nama_item(item)
        status = format_nilai(ambil(item, "status"))
        posisi = format_nilai(ambil(item, "posisi"))
        nomor = format_nilai(ambil(item, "nomor_punggung"))
        pasar = format_rupiah(ambil(item, "nilai_pasar_rp"))
        klub = format_nilai(ambil(item, "klub_pinjaman"))

        if pemain_pinjam(item):
            status = f"Dipinjamkan ke {klub}"

        if any(kata in q for kata in kata_nomor):
            return (
                f"### Nomor Punggung {nama}\n\n"
                f"Nomor punggung: **{nomor}**"
            )

        if any(kata in q for kata in kata_nilai_pasar):
            return (
                f"### Nilai Pasar {nama}\n\n"
                f"Nilai pasar: **Rp {pasar}**"
            )

        if any(kata in q for kata in kata_penampilan):
            return (
                f"### Statistik Penampilan {nama}\n\n"
                f"Total penampilan: **{format_nilai(ambil(item, 'penampilan'))}**"
            )

        if any(kata in q for kata in kata_menit):
            return (
                f"### Statistik Menit Bermain {nama}\n\n"
                f"Total menit bermain: **{format_nilai(ambil(item, 'menit_bermain'))} menit**"
            )

        if any(kata in q for kata in kata_gol):
            return (
                f"### Statistik Gol {nama}\n\n"
                f"Total gol: **{format_nilai(ambil(item, 'gol'))}**"
            )

        if any(kata in q for kata in kata_assist):
            return (
                f"### Statistik Assist {nama}\n\n"
                f"Total assist: **{format_nilai(ambil(item, 'assist'))}**"
            )

        if any(kata in q for kata in kata_clean_sheet):
            return (
                f"### Statistik Clean Sheet {nama}\n\n"
                f"Clean sheet: **{format_nilai(ambil(item, 'clean_sheet'))}**"
            )

        return (
            f"### Profil Pemain: {nama}\n\n"
            f"- Musim: **{format_nilai(ambil(item, 'musim'))}**\n"
            f"- Nomor punggung: **{nomor}**\n"
            f"- Posisi: **{posisi}**\n"
            f"- Kode posisi: **{format_nilai(ambil(item, 'kode_posisi'))}**\n"
            f"- Status: **{status}**\n"
            f"- Nilai pasar: **Rp {pasar}**\n"
            f"- Penampilan: **{format_nilai(ambil(item, 'penampilan'))}**\n"
            f"- Menit bermain: **{format_nilai(ambil(item, 'menit_bermain'))}**\n"
            f"- Gol: **{format_nilai(ambil(item, 'gol'))}**\n"
            f"- Assist: **{format_nilai(ambil(item, 'assist'))}**\n"
            f"- Clean sheet: **{format_nilai(ambil(item, 'clean_sheet'))}**"
        )

    klub_ditemukan = [
        item for item in semua_pemain
        if pemain_pinjam(item)
        and item.get("klub_pinjaman")
        and teks_normal(item["klub_pinjaman"]) in q
    ]

    if klub_ditemukan:
        hasil = [
            f"### Pemain Persib yang Dipinjamkan ke {klub_ditemukan[0]['klub_pinjaman']}",
            ""
        ]

        for item in klub_ditemukan:
            hasil.append(
                f"- **{nama_item(item)}** "
                f"({format_nilai(ambil(item, 'kode_posisi'))})"
            )

        return "\n".join(hasil)

    posisi_dipilih = None

    for kode, posisi in kelompok_posisi.items():
        if any(kata in q for kata in posisi["kata"]):
            posisi_dipilih = kode
            break

    if cari_pinjam:
        pemain = [
            item for item in semua_pemain
            if pemain_pinjam(item)
        ]
    else:
        pemain = [
            item for item in semua_pemain
            if pemain_aktif(item)
        ]

    if posisi_dipilih:
        pemain = [
            item for item in pemain
            if str(item.get("kode_posisi") or "").upper() == posisi_dipilih
        ]

    if not pemain:
        return "Maaf, belum ada data pemain yang sesuai dengan pertanyaan tersebut."

    judul = (
        "Pemain Persib yang Sedang Dipinjamkan"
        if cari_pinjam
        else "Skuad Aktif Persib Bandung"
    )

    if posisi_dipilih:
        judul += f" - {kelompok_posisi[posisi_dipilih]['nama']}"

    hasil = [
        f"### {judul}",
        f"Musim: **{data_pemain['musim']}**",
        ""
    ]

    if posisi_dipilih:
        for item in pemain:
            baris = f"- **{nama_item(item)}**"

            if cari_pinjam and item.get("klub_pinjaman"):
                baris += f" — {item['klub_pinjaman']}"

            hasil.append(baris)
    else:
        for kode, posisi in kelompok_posisi.items():
            daftar = [
                item for item in pemain
                if str(item.get("kode_posisi") or "").upper() == kode
            ]

            if daftar:
                hasil.append(f"**{posisi['nama']} ({kode})**")

                for item in daftar:
                    baris = f"- {nama_item(item)}"

                    if cari_pinjam and item.get("klub_pinjaman"):
                        baris += f" — {item['klub_pinjaman']}"

                    hasil.append(baris)

                hasil.append("")

    hasil.append("_Data berdasarkan database pemain yang tersedia._")

    return "\n".join(hasil)


def deteksi_pertanyaan_trofi(pertanyaan):
    teks = teks_normal(pertanyaan)

    kata_trofi = [
        "trofi", "trof", "gelar", "juara", "prestasi",
        "pencapaian", "perserikatan", "liga indonesia",
        "liga 1", "liga super", "super league", "isl",
        "kompetisi"
    ]

    pola_musim = [
        r"\b\d{4}/\d{2}\b",
        r"\b\d{4}/\d{4}\b",
        r"\b\d{4}\b"
    ]

    pertanyaan_umum = [
        "apa saja gelar",
        "sejarah gelar",
        "daftar gelar",
        "berapa kali juara",
        "kapan persib juara",
        "gelar juara persib",
        "prestasi persib",
        "berapa trofi",
        "jumlah trofi",
        "total trofi",
        "trofi persib ada berapa",
        "berapa banyak trofi persib",
        "berapa gelar persib",
        "jumlah gelar persib",
        "total gelar persib",
        "persib sudah berapa kali juara",
        "persib pernah juara apa saja",
        "daftar juara persib",
        "gelar yang pernah diraih persib",
        "berapa kompetisi yang dimenangkan persib"
    ]

    ada_kata_trofi = any(kata in teks for kata in kata_trofi)
    ada_musim = any(re.search(pola, teks) for pola in pola_musim)

    return (
        ada_kata_trofi
        or (
            ada_musim
            and any(
                kata in teks
                for kata in ["persib", "juara", "gelar", "trofi"]
            )
        )
        or any(kata in teks for kata in pertanyaan_umum)
    )


def deteksi_topik(pertanyaan):
    hasil = model_oos.predict([pertanyaan])[0]
    probabilitas = model_oos.predict_proba([pertanyaan])[0]
    indeks = list(model_oos.classes_).index(hasil)
    skor = float(probabilitas[indeks])

    return hasil, skor


def prediksi_ml(pertanyaan):
    intent_tag = model_ml.predict([pertanyaan])[0]

    if intent_tag == "pemain":
        return intent_tag, jawaban_pemain(pertanyaan)

    return intent_tag, cari_jawaban(intent_tag)


def prediksi_dl(pertanyaan):
    sequence = tokenizer_dl.texts_to_sequences([pertanyaan])

    padded = pad_sequences(
        sequence,
        maxlen=config_dl["max_length"],
        padding="post"
    )

    probabilitas = model_dl.predict(padded, verbose=0)[0]
    index_intent = np.argmax(probabilitas)
    confidence = float(np.max(probabilitas))

    intent_tag = label_encoder.inverse_transform([index_intent])[0]

    if confidence < 0.25:
        return (
            "Tidak dikenali",
            "Maaf, saya belum memahami pertanyaan tersebut. "
            "Coba tanyakan hal lain tentang Persib Bandung."
        )

    if intent_tag == "pemain":
        return intent_tag, jawaban_pemain(pertanyaan)

    return intent_tag, cari_jawaban(intent_tag)


def prediksi_knowledge(pertanyaan):
    if knowledge is None:
        return (
            "Database berita Persib belum tersedia. "
            "Fitur pencarian berita InfoBDG belum dapat digunakan."
        )

    hasil = knowledge.cari_artikel(
        pertanyaan,
        jumlah=3,
        batas_skor=0.03
    )

    if not hasil:
        return "Maaf, belum ditemukan artikel yang relevan dalam database berita Persib."

    jawaban = "### Hasil pencarian berita Persib\n\n"

    for i, artikel in enumerate(hasil, 1):
        tanggal = artikel["tanggal"]

        if pd.notna(tanggal):
            tanggal = pd.to_datetime(tanggal).strftime("%d-%m-%Y")
        else:
            tanggal = "Tanggal tidak tersedia"

        konten = str(artikel["konten"]).strip()

        if len(konten) > 500:
            konten = konten[:500].rsplit(" ", 1)[0] + "..."

        jawaban += f"**{i}. {artikel['judul']}**\n\n"
        jawaban += f"Tanggal: {tanggal}\n\n"
        jawaban += f"{konten}\n\n"
        jawaban += f"Skor relevansi: {artikel['skor']:.4f}\n\n"

        if artikel.get("url"):
            jawaban += f"[Baca artikel selengkapnya]({artikel['url']})\n\n"

        jawaban += "---\n\n"

    jawaban += "_Sumber: Database berita InfoBDG._"

    return jawaban


def serialisasi_sumber_gemini(data_sumber, batas=10000):
    if data_sumber is None:
        return "Data tidak tersedia."

    if isinstance(data_sumber, pd.DataFrame):
        if data_sumber.empty:
            return "Data kosong."
        teks = data_sumber.to_json(
            orient="records",
            force_ascii=False,
            date_format="iso"
        )
    elif isinstance(data_sumber, dict):
        bagian = []
        for nama, isi in data_sumber.items():
            bagian.append(
                f"{nama}: {serialisasi_sumber_gemini(isi, batas=min(batas, 5000))}"
            )
        teks = "\\n".join(bagian)
    elif isinstance(data_sumber, (list, tuple)):
        teks = json.dumps(
            data_sumber,
            ensure_ascii=False,
            default=str
        )
    else:
        teks = str(data_sumber)

    if len(teks) > batas:
        teks = teks[:batas] + "\\n[Data dipotong untuk membatasi panjang konteks.]"

    return teks


def cari_konteks_gemini(pertanyaan):
    teks = teks_normal(pertanyaan)

    kata_pemain = [
        "pemain", "skuad", "squad", "posisi", "kiper", "penjaga gawang",
        "bek", "defender", "gelandang", "midfielder", "penyerang",
        "striker", "forward", "top scorer", "top skor", "nilai pasar",
        "market value", "nomor punggung", "statistik pemain", "assist",
        "clean sheet", "menit bermain", "penampilan"
    ]

    pertanyaan_pemain = any(kata in teks for kata in kata_pemain)

    if pertanyaan_pemain:
        return (
            "===== DATABASE PEMAIN PERSIB =====\n"
            + serialisasi_sumber_gemini(data_pemain, 20000)
        )

    sumber = {
        "DATABASE PEMAIN": data_pemain,
        "DATABASE PELATIH": df_pelatih,
        "RINGKASAN PELATIH": df_ringkasan_pelatih,
        "DATABASE TROFI": df_trofi,
        "STATISTIK PERSIB MAUNG DALAM ANGKA": df_statistik,
        "DATABASE PERTANDINGAN": df_pertandingan
    }

    batas_sumber = {
        "DATABASE PEMAIN": 10000,
        "DATABASE PELATIH": 7000,
        "RINGKASAN PELATIH": 5000,
        "DATABASE TROFI": 7000,
        "STATISTIK PERSIB MAUNG DALAM ANGKA": 10000,
        "DATABASE PERTANDINGAN": 10000
    }

    konteks = []

    for nama, isi in sumber.items():
        konteks.append(
            f"\n===== {nama} =====\n"
            f"{serialisasi_sumber_gemini(isi, batas_sumber[nama])}"
        )

    if knowledge is not None:
        try:
            hasil = knowledge.cari_artikel(
                pertanyaan,
                jumlah=3,
                batas_skor=0.03
            )

            for i, artikel in enumerate(hasil or [], 1):
                tanggal = artikel.get("tanggal")

                if pd.notna(tanggal):
                    tanggal = pd.to_datetime(tanggal).strftime("%d-%m-%Y")
                else:
                    tanggal = "Tanggal tidak tersedia"

                konteks.append(
                    f"\n===== ARTIKEL BERITA {i} =====\n"
                    f"Judul: {artikel.get('judul', 'Tidak tersedia')}\n"
                    f"Tanggal: {tanggal}\n"
                    f"Isi: {str(artikel.get('konten', ''))[:2500]}\n"
                    f"URL: {artikel.get('url', '')}"
                )
        except Exception:
            pass

    hasil_konteks = "\n\n".join(konteks)

    if not hasil_konteks.strip():
        return None

    return hasil_konteks


def prediksi_gemini(pertanyaan):
    konteks = cari_konteks_gemini(pertanyaan)

    if not konteks:
        return "Database informasi Persib belum tersedia untuk menjawab pertanyaan ini."

    instruksi = f"""
Kamu adalah Persib AI Chatbot, asisten virtual yang membantu Bobotoh
mendapatkan informasi tentang Persib Bandung.

Jawab menggunakan bahasa Indonesia yang natural, ramah, dan mudah dipahami.
Fokus pada Persib Bandung dan jawab sesuai pertanyaan pengguna.
Gunakan hanya sumber yang relevan dengan pertanyaan pengguna.
Jika pertanyaan meminta daftar pemain, skuad, atau posisi pemain, gunakan
DATABASE PEMAIN PERSIB sebagai satu-satunya sumber jawaban.
Jangan menjawab pertanyaan pemain menggunakan database trofi, prestasi,
kompetisi, berita, atau statistik klub.
Jangan mengarang nama pemain, posisi, angka statistik, nilai pasar, tanggal,
hasil pertandingan, riwayat pelatih, atau gelar juara.
Jika data tidak ditemukan dalam sumber, sampaikan dengan jelas bahwa informasi
tersebut belum tersedia dalam database.
Jika ada perbedaan musim atau periode, sebutkan periode yang tercantum pada data.
Jangan menganggap data dari satu musim berlaku untuk musim lainnya.
Bedakan data yang tercatat dengan kesimpulan atau analisis.
Jangan mengaku sebagai akun resmi atau perwakilan resmi Persib Bandung.
Gunakan format Markdown jika membantu keterbacaan jawaban.

SUMBER INFORMASI DATABASE PERSIB:
{konteks}

PERTANYAAN PENGGUNA:
{pertanyaan}

Berikan jawaban yang langsung menjawab pertanyaan berdasarkan sumber di atas.
"""

    try:
        client = load_gemini()

        response = client.models.generate_content(
            model="gemini-3.8-flash",
            contents=instruksi
        )

        if response.text:
            return response.text

        return "Gemini tidak menghasilkan jawaban. Coba ajukan pertanyaan dengan lebih spesifik."

    except Exception as error:
        return (
            "Gemini sedang tidak dapat diakses. "
            f"Detail kesalahan: {str(error)}"
        )


state = st.session_state
state.setdefault("messages", [])
state.setdefault("arsip", [])
state.setdefault("aktif", 0)

def buka_chat(index):
    if state.messages:
        if state.aktif == len(state.arsip):
            state.arsip.append(state.messages)
        else:
            state.arsip[state.aktif] = state.messages
    state.aktif = len(state.arsip) if index is None else index
    state.messages = [] if index is None else state.arsip[index]

def hapus_chat():
    if state.aktif < len(state.arsip):
        state.arsip.pop(state.aktif)
    state.messages = []
    state.aktif = len(state.arsip)

with st.sidebar:
    if os.path.isfile("logo_persib.png"):
        st.image("logo_persib.png", width=65)
    st.markdown('<div class="brand">PERSIB <span>AI</span></div>', unsafe_allow_html=True)
    st.button("＋　Chat baru", type="primary", on_click=buka_chat, args=(None,), use_container_width=True)
    pilihan_model = st.selectbox("Metode AI", [
        "Basic ML (SVM)", "Deep Learning", "Knowledge Retrieval (InfoBDG)", "Gemini API"
    ], key="pilihan_model_sidebar")
    st.markdown('<div class="tag">RIWAYAT SESI</div>', unsafe_allow_html=True)
    if not state.arsip and not state.messages:
        st.caption("Obrolanmu akan muncul di sini.")
    for i in reversed(range(len(state.arsip))):
        title = state.arsip[i][0]["content"]
        st.button(("●  " if i == state.aktif else "") + title[:34], help=title,
                  key=f"chat_{i}", on_click=buka_chat, args=(i,), use_container_width=True)
    if state.messages:
        st.button("Hapus chat ini", on_click=hapus_chat, use_container_width=True)
    st.caption("Riwayat hanya disimpan selama sesi ini.")

def tampil_detail(info):
    with st.expander("Detail pemrosesan AI"):
        for label, value in info.items():
            st.write(f"**{label}** · {value}")

pertanyaan = st.chat_input("Tanya soal Persib Bandung…")
if "pertanyaan_otomatis" in state:
    pertanyaan = state.pop("pertanyaan_otomatis")

if not state.messages and not pertanyaan:
    st.markdown("""
    <div class="hero"><div class="pitch"></div>
    <div class="tag">PERSIB BANDUNG　 /　 ASISTEN AI</div>
    <h1>Wilujeng sumping,<br><span>Bobotoh!</span></h1>
    <div>Yuk, ngobrol soal Maung Bandung.</div></div>
    """, unsafe_allow_html=True)
    st.markdown('<div class="tag">MULAI DARI PERTANYAAN INI</div>', unsafe_allow_html=True)
    prompts = [
        ("⚽  Top skor", "Siapa top scorer Persib musim ini?"),
        ("📈  Nilai pasar", "Berapa nilai pasar Thom Haye?"),
        ("📋  Pelatih", "Siapa saja pelatih Persib sepanjang sejarah?"),
        ("🏆  Prestasi", "Berapa jumlah gelar juara Persib?")
    ]
    for i, (judul, tanya) in enumerate(prompts):
        if i % 2 == 0:
            cols = st.columns(2)
        with cols[i % 2]:
            if st.button(f"**{judul}**  \n{tanya}", key=f"contoh_{i}", use_container_width=True):
                state.pertanyaan_otomatis = tanya
                st.rerun()
else:
    st.markdown(f'<div class="brand">PERSIB <span>AI</span></div><div class="tag">{pilihan_model}</div>', unsafe_allow_html=True)

for pesan in state.messages:
    with st.chat_message(pesan["role"]):
        st.markdown(pesan["content"])
        if "detail" in pesan:
            tampil_detail(pesan["detail"])

if pertanyaan:
    st.session_state.messages.append({
        "role": "user",
        "content": pertanyaan
    })

    with st.chat_message("user"):
        st.markdown(pertanyaan)

    with st.spinner("Maung sedang menyiapkan jawaban…"):
        pertanyaan_lower = teks_normal(pertanyaan)

        jawaban_trofi = jawaban_trofi_persib(
            pertanyaan,
            df_trofi,
            df_pelatih
        )

        jawaban_pelatih = jawaban_pelatih_persib(
            pertanyaan,
            df_pelatih,
            df_ringkasan_pelatih
        )

        jawaban_dataset = jawaban_data_persib(
            pertanyaan,
            df_statistik,
            df_pertandingan
        )

        kata_pemain = [
            "pemain",
            "skuad",
            "squad",
            "kiper",
            "penjaga gawang",
            "bek",
            "back",
            "defender",
            "pemain belakang",
            "lini belakang",
            "gelandang",
            "midfielder",
            "pemain tengah",
            "lini tengah",
            "penyerang",
            "striker",
            "forward",
            "pemain depan",
            "lini depan",
            "top scorer",
            "top skor",
            "pencetak gol terbanyak",
            "assist terbanyak",
            "asist terbanyak",
            "nilai pasar tertinggi",
            "market value",
            "nomor punggung",
            "nomor jersey",
            "menit bermain",
            "clean sheet",
            "nirbobol",
            "penampilan terbanyak",
            "pemain termahal",
            "berapa gol",
            "berapa assist",
            "berapa penampilan",
            "berapa menit",
            "statistik pemain",
            "statistik"
        ]

        nama_pemain_disebut = any(
            cocok_nama_pemain(
                pertanyaan,
                str(item.get("nama") or ""),
                data_pemain["pemain"]
            )
            for item in data_pemain["pemain"]
            if item.get("nama")
        )

        klub_disebut = any(
            item.get("klub_pinjaman")
            and teks_normal(item["klub_pinjaman"]) in pertanyaan_lower
            for item in data_pemain["pemain"]
        )

        pertanyaan_data_pemain = (
            any(kata in pertanyaan_lower for kata in kata_pemain)
            or nama_pemain_disebut
            or klub_disebut
        )

        pertanyaan_trofi = deteksi_pertanyaan_trofi(pertanyaan)

        if pilihan_model == "Gemini API":
            status_topik = "diperiksa melalui seluruh database"
            skor_topik = 1.0
            intent = "gemini_api"
            jawaban = prediksi_gemini(pertanyaan)

        elif pertanyaan_trofi and jawaban_trofi is not None:
            status_topik = "in_scope"
            skor_topik = 1.0
            intent = "trofi"
            jawaban = (
                "Maaf, data prestasi atau kompetisi untuk pertanyaan tersebut "
                "belum ditemukan dalam database trofi Persib."
            )

        elif pertanyaan_data_pemain:
            status_topik = "in_scope"
            skor_topik = 1.0
            intent = "pemain"
            jawaban = jawaban_pemain(pertanyaan)

        elif jawaban_pelatih is not None:
            status_topik = "in_scope"
            skor_topik = 1.0
            intent = "pelatih"
            jawaban = jawaban_pelatih

        elif jawaban_dataset is not None:
            status_topik = "in_scope"
            skor_topik = 1.0
            intent = "dataset_persib"
            jawaban = jawaban_dataset

        else:
            status_topik, skor_topik = deteksi_topik(pertanyaan)

            if status_topik == "out_of_scope":
                jawaban = (
                    "Maaf, saya hanya dapat menjawab pertanyaan "
                    "seputar Persib Bandung. Yuk, tanyakan sesuatu "
                    "tentang Maung Bandung! ⚽"
                )
                intent = "out_of_scope"

            elif pilihan_model == "Basic ML (SVM)":
                intent, jawaban = prediksi_ml(pertanyaan)

            elif pilihan_model == "Deep Learning":
                intent, jawaban = prediksi_dl(pertanyaan)

            else:
                intent = "knowledge_retrieval"
                jawaban = prediksi_knowledge(pertanyaan)


    detail = {"Deteksi topik": status_topik, "Skor": f"{skor_topik:.4f}",
              "Intent": intent, "Metode": pilihan_model}
    with st.chat_message("assistant"):
        st.markdown(jawaban)
        tampil_detail(detail)
    state.messages.append({"role": "assistant", "content": jawaban, "detail": detail})
    if state.aktif == len(state.arsip):
        state.arsip.append(state.messages)
        st.rerun()
