
import requests
from bs4 import BeautifulSoup
from bs4.element import Tag
from urllib.robotparser import RobotFileParser
import pandas as pd
import time
import re
import os
import json
from datetime import datetime
from urllib.parse import urlparse

FILE_URL = "url_persib.txt"
FILE_HASIL = "hasil_scraping_persib.csv"

JEDA = 3
MAKS_PERCOBAAN = 3
USER_AGENT = "PersibAcademicResearchBot/1.0"

PERBARUI_ARTIKEL_LAMA = True

KOLOM = [
    "judul",
    "tanggal",
    "kategori",
    "url",
    "konten",
    "deskripsi",
    "waktu_scraping",
    "status"
]

session = requests.Session()
session.headers.update({
    "User-Agent": USER_AGENT,
    "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8",
    "Accept-Language": "id-ID,id;q=0.9,en;q=0.8"
})

def bersihkan_teks(teks):
    teks = re.sub(r"\s+", " ", str(teks))
    teks = re.sub(r"\s+([.,!?;:])", r"\1", teks)
    return teks.strip()

def ambil_json_ld(soup):
    hasil = []

    for script in soup.find_all("script", type="application/ld+json"):
        try:
            data = json.loads(script.string or script.get_text())

            if isinstance(data, list):
                hasil.extend(data)
            else:
                hasil.append(data)

        except (json.JSONDecodeError, TypeError):
            continue

    return hasil

def cari_data_json(data, kunci):
    for item in data:
        if not isinstance(item, dict):
            continue

        tipe = item.get("@type", [])
        if isinstance(tipe, str):
            tipe = [tipe]

        if any(
            nama in tipe
            for nama in ["NewsArticle", "Article", "BlogPosting"]
        ):
            nilai = item.get(kunci)

            if nilai:
                if isinstance(nilai, dict):
                    return nilai.get("@value") or nilai.get("name") or ""
                return nilai

        graph = item.get("@graph", [])

        if isinstance(graph, list):
            nilai = cari_data_json(graph, kunci)

            if nilai:
                return nilai

    return ""

def ambil_konten(soup):
    kandidat = [
        "div.entry-content",
        "div.post-content",
        "div.td-post-content",
        "div.article-content",
        "div.single-post-content",
        "div.content-post",
        "article .entry-content",
        "article .post-content",
        "article"
    ]

    elemen_terbaik = None
    panjang_terbaik = 0

    for selector in kandidat:
        for elemen in soup.select(selector):
            teks = elemen.get_text(" ", strip=True)

            if len(teks) > panjang_terbaik:
                panjang_terbaik = len(teks)
                elemen_terbaik = elemen

    if elemen_terbaik is None:
        elemen_terbaik = soup.body

    if elemen_terbaik is None:
        return ""

    elemen = BeautifulSoup(str(elemen_terbaik), "html.parser")

    bagian_tidak_diperlukan = [
        "script",
        "style",
        "nav",
        "footer",
        "header",
        "aside",
        "form",
        "button",
        "iframe",
        "figure",
        ".sharedaddy",
        ".share",
        ".social-share",
        ".related-post",
        ".related-posts",
        ".author-box",
        ".post-tags",
        ".post-navigation",
        ".comments-area",
        ".comment-respond",
        ".advertisement",
        ".ads",
        ".newsletter",
        ".breadcrumb",
        ".pagination"
    ]

    for selector in bagian_tidak_diperlukan:
        for tag in elemen.select(selector):
            tag.decompose()

    bagian = []

    for tag in elemen.find_all([
        "h2",
        "h3",
        "h4",
        "p",
        "li",
        "blockquote"
    ]):
        teks = bersihkan_teks(tag.get_text(" ", strip=True))

        if len(teks) < 20:
            continue

        if teks not in bagian:
            bagian.append(teks)

    konten = " ".join(bagian)

    if len(konten) < 100:
        konten = bersihkan_teks(elemen.get_text(" ", strip=True))

    return bersihkan_teks(konten)

def ambil_artikel(url):
    response = session.get(url, timeout=40)
    response.raise_for_status()

    soup = BeautifulSoup(response.text, "html.parser")
    json_ld = ambil_json_ld(soup)

    judul = ""
    elemen_judul = soup.select_one(
        "h1.entry-title, h1.post-title, article h1, h1"
    )

    if elemen_judul:
        judul = bersihkan_teks(elemen_judul.get_text(" ", strip=True))

    if not judul:
        judul = bersihkan_teks(
            cari_data_json(json_ld, "headline")
        )

    if not judul:
        elemen_meta = soup.find("meta", property="og:title")

        if elemen_meta:
            judul = bersihkan_teks(elemen_meta.get("content", ""))

    tanggal = ""
    elemen_tanggal = soup.select_one(
        "time[datetime], .entry-date, .post-date"
    )

    if elemen_tanggal:
        tanggal = (
            elemen_tanggal.get("datetime")
            or elemen_tanggal.get("content")
            or elemen_tanggal.get_text(" ", strip=True)
        )

    if not tanggal:
        tanggal = cari_data_json(json_ld, "datePublished")

    if not tanggal:
        elemen_meta = soup.find(
            "meta",
            property="article:published_time"
        )

        if elemen_meta:
            tanggal = elemen_meta.get("content", "")

    kategori = ""
    elemen_kategori = soup.select_one(
        "a[rel='category tag'], .cat-links a, .post-category a"
    )

    if elemen_kategori:
        kategori = bersihkan_teks(
            elemen_kategori.get_text(" ", strip=True)
        )

    deskripsi = ""
    elemen_deskripsi = soup.find(
        "meta",
        attrs={"name": "description"}
    )

    if elemen_deskripsi:
        deskripsi = bersihkan_teks(
            elemen_deskripsi.get("content", "")
        )

    konten = ambil_konten(soup)

    if not konten:
        konten = cari_data_json(json_ld, "articleBody")
        konten = bersihkan_teks(konten)

    if not judul or len(konten) < 100:
        raise ValueError("Judul atau konten artikel tidak lengkap")

    return {
        "judul": judul,
        "tanggal": tanggal,
        "kategori": kategori,
        "url": url,
        "konten": konten,
        "deskripsi": deskripsi,
        "waktu_scraping": datetime.now().isoformat(timespec="seconds"),
        "status": "berhasil"
    }

print("Mengambil aturan robots.txt...")

robots_url = "https://www.infobdg.com/robots.txt"

response_robots = session.get(
    robots_url,
    timeout=30
)

response_robots.raise_for_status()

robots = RobotFileParser()
robots.set_url(robots_url)
robots.parse(response_robots.text.splitlines())

print("Aturan robots.txt berhasil dibaca.")

if not os.path.exists(FILE_URL):
    raise FileNotFoundError(
        f"File {FILE_URL} tidak ditemukan."
    )

with open(FILE_URL, "r", encoding="utf-8") as file:
    urls = list(dict.fromkeys(
        line.strip()
        for line in file
        if line.strip().startswith("https://www.infobdg.com/")
    ))

if os.path.exists(FILE_HASIL):
    df_lama = pd.read_csv(FILE_HASIL)
    df_lama = df_lama.reindex(columns=KOLOM)
    hasil = df_lama.to_dict("records")
else:
    hasil = []

database = {
    str(item["url"]): item
    for item in hasil
    if item.get("url")
}

if PERBARUI_ARTIKEL_LAMA:
    daftar_scraping = urls
else:
    daftar_scraping = [
        url for url in urls
        if url not in database
    ]

print("\n================================")
print("PERSIB INFOBDG SCRAPER")
print("================================")
print("Total URL:", len(urls))
print("Artikel tersimpan:", len(database))
print("Mode pembaruan:", PERBARUI_ARTIKEL_LAMA)
print("URL yang akan diproses:", len(daftar_scraping))

berhasil = 0
gagal = 0
dilewati = 0
terakhir_request = 0

for i, url in enumerate(daftar_scraping, start=1):

    domain = urlparse(url).netloc.lower()

    if domain not in ["www.infobdg.com", "infobdg.com"]:
        print(f"[{i}/{len(daftar_scraping)}] URL tidak valid: {url}")
        gagal += 1
        continue

    if not robots.can_fetch(USER_AGENT, url):
        print(f"[{i}/{len(daftar_scraping)}] Dilewati robots.txt")
        dilewati += 1
        continue

    artikel_berhasil = False

    for percobaan in range(1, MAKS_PERCOBAAN + 1):

        waktu_tunggu = JEDA - (
            time.time() - terakhir_request
        )

        if waktu_tunggu > 0:
            time.sleep(waktu_tunggu)

        try:
            data = ambil_artikel(url)
            terakhir_request = time.time()

            database[url] = data
            berhasil += 1
            artikel_berhasil = True

            pd.DataFrame(
                list(database.values()),
                columns=KOLOM
            ).to_csv(
                FILE_HASIL,
                index=False,
                encoding="utf-8-sig"
            )

            print(
                f"[{i}/{len(daftar_scraping)}] "
                f"Berhasil: {data['judul']}"
            )

            break

        except requests.exceptions.SSLError as error:
            print("Error SSL:", error)
            raise

        except requests.exceptions.HTTPError as error:
            status = error.response.status_code

            print(
                f"[{i}/{len(daftar_scraping)}] "
                f"HTTP {status}, "
                f"percobaan {percobaan}/{MAKS_PERCOBAAN}"
            )

            if status == 429 or status >= 500 or status == 408:
                if percobaan < MAKS_PERCOBAAN:
                    time.sleep(10 * percobaan)
                    continue

            break

        except requests.RequestException as error:
            print(
                f"[{i}/{len(daftar_scraping)}] "
                f"Gangguan jaringan: {error}"
            )

            if percobaan < MAKS_PERCOBAAN:
                time.sleep(10 * percobaan)

        except Exception as error:
            print(
                f"[{i}/{len(daftar_scraping)}] "
                f"Gagal mengambil artikel: {error}"
            )
            break

    if not artikel_berhasil:
        gagal += 1
        print(f"[{i}/{len(daftar_scraping)}] Gagal: {url}")

print("\n================================")
print("SCRAPING SELESAI")
print("================================")
print("Total URL:", len(urls))
print("Berhasil diperbarui:", berhasil)
print("Gagal:", gagal)
print("Dilewati robots.txt:", dilewati)
print("Total artikel tersimpan:", len(database))
print("File hasil:", FILE_HASIL)

if os.path.exists(FILE_HASIL):
    df_akhir = pd.read_csv(FILE_HASIL)

    print("\nPemeriksaan database:")
    print("Jumlah artikel:", len(df_akhir))
    print("Kolom:", list(df_akhir.columns))
    print("Rata-rata panjang konten:",
          int(df_akhir["konten"].fillna("").str.len().mean()))
