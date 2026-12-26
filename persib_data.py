
import re
import pandas as pd
import unicodedata
from datetime import datetime


def load_persib_data(
    file_statistik="dataset_persib_maung_dalam_angka.xlsx",
    file_pertandingan="dataset_pertandingan_persib.csv"
):
    excel = pd.ExcelFile(file_statistik)

    statistik = {
        nama_sheet: pd.read_excel(
            file_statistik,
            sheet_name=nama_sheet
        ).fillna("")
        for nama_sheet in excel.sheet_names
    }

    pertandingan = pd.read_csv(file_pertandingan).fillna("")
    pertandingan.columns = [
        str(kolom).strip().upper()
        for kolom in pertandingan.columns
    ]

    kolom_wajib = {
        "MUSIM", "TGL", "TUAN RUMAH", "SKOR",
        "TAMU", "HASIL", "KOMPETISI"
    }

    if not kolom_wajib.issubset(set(pertandingan.columns)):
        raise ValueError(
            "Kolom dataset pertandingan tidak sesuai. "
            f"Kolom yang ditemukan: {pertandingan.columns.tolist()}"
        )

    return statistik, pertandingan


def load_data_pemain(file_pemain="data_pemain.xlsx"):
    daftar = pd.read_excel(
        file_pemain,
        sheet_name="Sheet1",
        header=0
    )

    daftar.columns = [
        str(kolom).strip()
        for kolom in daftar.columns
    ]

    kolom_wajib = [
        "No",
        "Musim",
        "Nama",
        "Nomor Punggung",
        "Nilai Pasar (Rp)",
        "Posisi",
        "Kode Posisi",
        "Status",
        "Klub Pinjaman",
        "Penampilan",
        "Menit Bermain",
        "Gol",
        "Assist",
        "Clean Sheet"
    ]

    kolom_hilang = [
        kolom for kolom in kolom_wajib
        if kolom not in daftar.columns
    ]

    if kolom_hilang:
        raise ValueError(
            "Kolom data pemain tidak sesuai. "
            f"Kolom yang belum ditemukan: {kolom_hilang}. "
            f"Kolom ditemukan: {daftar.columns.tolist()}"
        )

    daftar = daftar[kolom_wajib].copy()
    daftar = daftar.dropna(subset=["Nama"])
    daftar = daftar[
        daftar["Nama"].astype(str).str.strip() != ""
    ]
    daftar = daftar.fillna("")

    kolom_angka = [
        "No",
        "Nomor Punggung",
        "Penampilan",
        "Menit Bermain",
        "Gol",
        "Assist",
        "Clean Sheet"
    ]

    for kolom in kolom_angka:
        daftar[kolom] = pd.to_numeric(
            daftar[kolom],
            errors="coerce"
        )

    daftar["Nama"] = daftar["Nama"].astype(str).str.strip()
    daftar["Posisi"] = daftar["Posisi"].astype(str).str.strip()
    daftar["Kode Posisi"] = daftar["Kode Posisi"].astype(str).str.strip()
    daftar["Status"] = daftar["Status"].astype(str).str.strip()
    daftar["Klub Pinjaman"] = daftar["Klub Pinjaman"].astype(str).str.strip()

    daftar["_nilai_pasar_juta"] = daftar[
        "Nilai Pasar (Rp)"
    ].apply(_konversi_nilai_pasar)

    return daftar


def load_data_pelatih(file_pelatih="data_pelatih_persib.xlsx"):
    daftar = pd.read_excel(
        file_pelatih,
        sheet_name="Daftar Pelatih Persib",
        header=3
    )

    daftar.columns = [
        str(kolom).strip()
        for kolom in daftar.columns
    ]

    kolom_wajib = [
        "No",
        "Nama Pelatih",
        "Negara",
        "Periode di Persib",
        "Gelar bersama Persib"
    ]

    if not set(kolom_wajib).issubset(set(daftar.columns)):
        raise ValueError(
            "Kolom data pelatih tidak sesuai. "
            f"Kolom ditemukan: {daftar.columns.tolist()}"
        )

    daftar = daftar.dropna(subset=["Nama Pelatih"]).copy()
    daftar = daftar[
        daftar["Nama Pelatih"].astype(str).str.strip() != ""
    ]
    daftar = daftar.fillna("")
    daftar["No"] = pd.to_numeric(daftar["No"], errors="coerce")
    daftar["Negara"] = daftar["Negara"].astype(str).str.strip()

    daftar.loc[
        daftar["Nama Pelatih"].astype(str).str.strip().str.lower()
        == "deny syamsudin",
        "Negara"
    ] = "Indonesia"

    ringkasan = pd.read_excel(
        file_pelatih,
        sheet_name="Ringkasan",
        header=None
    ).fillna("")

    return daftar, ringkasan


def load_data_trofi(file_trofi="data_trofi_persib.xlsx"):
    daftar = pd.read_excel(
        file_trofi,
        sheet_name="Gelar Juara Persib",
        header=3
    )

    daftar.columns = [
        str(kolom).strip()
        for kolom in daftar.columns
    ]

    kolom_wajib = [
        "No",
        "Musim",
        "Era",
        "Kompetisi",
        "Juara",
        "Klasemen Persib",
        "Keterangan"
    ]

    kolom_hilang = [
        kolom for kolom in kolom_wajib
        if kolom not in daftar.columns
    ]

    if kolom_hilang:
        raise ValueError(
            "Kolom dataset trofi tidak sesuai. "
            f"Kolom yang belum ditemukan: {kolom_hilang}. "
            f"Kolom ditemukan: {daftar.columns.tolist()}"
        )

    daftar = daftar[kolom_wajib].copy()
    daftar = daftar.dropna(subset=["Musim"])
    daftar = daftar.fillna("")
    daftar["No"] = pd.to_numeric(daftar["No"], errors="coerce")

    return daftar


def _normalisasi_teks(teks):
    teks = str(teks).lower().strip()
    teks = unicodedata.normalize("NFKD", teks)
    teks = "".join(
        karakter for karakter in teks
        if not unicodedata.combining(karakter)
    )
    return teks


def _teks(nilai):
    if pd.isna(nilai):
        return ""
    return str(nilai).strip()


def _format_angka(nilai):
    try:
        angka = float(nilai)

        if angka.is_integer():
            return str(int(angka))

        return str(angka).replace(".", ",")

    except (TypeError, ValueError):
        return _teks(nilai)


def _konversi_nilai_pasar(nilai):
    if pd.isna(nilai):
        return 0

    teks = str(nilai).lower().strip()

    if teks in ["", "-", "nan", "none"]:
        return 0

    teks = teks.replace("rp", "").replace(" ", "")
    cocok = re.search(r"\d+(?:[.,]\d+)?", teks)

    if not cocok:
        return 0

    angka = float(cocok.group().replace(",", "."))

    if "milyar" in teks or "miliar" in teks:
        return angka * 1000

    if "juta" in teks:
        return angka

    return angka / 1000000


def _format_nilai_pasar(nilai):
    teks = _teks(nilai)

    if not teks or teks == "-":
        return "Belum tersedia"

    if teks.lower().startswith("rp"):
        return teks

    return f"Rp {teks}"


def _format_statistik_pemain(nilai):
    if pd.isna(nilai):
        return "0"

    return _format_angka(nilai)


def _nama_tim_persib(kolom):
    nama = kolom.astype(str).str.strip().str.lower()
    return nama.isin(["persib", "persib bandung"])


def _filter_persib(dataframe):
    tuan_rumah = _nama_tim_persib(dataframe["TUAN RUMAH"])
    tamu = _nama_tim_persib(dataframe["TAMU"])

    return dataframe[tuan_rumah | tamu].copy()


def _jawaban_tabel(judul, dataframe, batas=10):
    if dataframe.empty:
        return None

    hasil = f"### {judul}\n\n"

    for _, baris in dataframe.head(batas).iterrows():
        bagian = []

        for kolom, nilai in baris.items():
            nilai = _teks(nilai)

            if nilai:
                bagian.append(
                    f"**{kolom.replace('_', ' ').title()}:** {nilai}"
                )

        hasil += "- " + " · ".join(bagian) + "\n"

    if len(dataframe) > batas:
        hasil += (
            f"\nMenampilkan {batas} dari "
            f"{len(dataframe)} data yang cocok."
        )

    return hasil


def _jawaban_ringkasan(q, statistik):
    sheet = statistik.get("Ringkasan")

    if sheet is None:
        return None

    kata_kunci = {
        "menang": ["menang", "kemenangan"],
        "seri": ["seri", "imbang"],
        "kalah": ["kalah", "kekalahan"],
        "win_rate_persen": [
            "win rate", "persentase kemenangan", "rasio kemenangan"
        ],
        "tidak_terkalahkan_persen": [
            "tidak terkalahkan", "persentase tidak terkalahkan"
        ],
        "gol_persib": [
            "jumlah gol", "gol persib", "berapa gol", "mencetak gol"
        ],
        "kebobolan": ["kebobolan", "jumlah kebobolan"],
        "selisih_gol": ["selisih gol"],
        "clean_sheet": ["clean sheet"],
        "total_pertandingan": [
            "total pertandingan", "jumlah pertandingan", "berapa pertandingan"
        ],
        "total_trofi_liga": ["trofi liga", "gelar liga"],
        "rata_rata_gol_per_laga": [
            "rata rata gol", "rata-rata gol", "rata-rata mencetak gol"
        ],
        "rata_rata_kebobolan_per_laga": [
            "rata rata kebobolan", "rata-rata kebobolan"
        ],
        "tahun_tersibuk": ["tahun tersibuk"],
        "pertandingan_tahun_tersibuk": ["pertandingan tahun tersibuk"],
        "imbang_0_0": ["imbang 0 0", "hasil imbang 0 0", "skor 0 0"]
    }

    kata_prioritas = [
        "tidak_terkalahkan_persen",
        "rata_rata_kebobolan_per_laga",
        "rata_rata_gol_per_laga",
        "pertandingan_tahun_tersibuk",
        "total_pertandingan",
        "win_rate_persen",
        "gol_persib",
        "selisih_gol",
        "clean_sheet",
        "total_trofi_liga",
        "tahun_tersibuk",
        "imbang_0_0",
        "kebobolan",
        "menang",
        "seri",
        "kalah"
    ]

    for metrik in kata_prioritas:
        kata = kata_kunci.get(metrik, [])

        if any(k in q for k in kata):
            data = sheet[
                sheet["metrik"].astype(str).str.strip().str.lower()
                == metrik
            ]

            if not data.empty:
                baris = data.iloc[0]
                nilai = _format_angka(baris["nilai"])
                keterangan = _teks(baris.get("keterangan", ""))

                nama = metrik.replace("_", " ").title()

                jawaban = (
                    f"### Statistik Persib\n\n"
                    f"**{nama}: {nilai}**"
                )

                if metrik == "win_rate_persen":
                    jawaban = f"### Statistik Persib\n\n**Win rate: {nilai}%**"

                if metrik == "tidak_terkalahkan_persen":
                    jawaban = (
                        f"### Statistik Persib\n\n"
                        f"**Tidak terkalahkan: {nilai}%**"
                    )

                if metrik in [
                    "rata_rata_gol_per_laga",
                    "rata_rata_kebobolan_per_laga"
                ]:
                    jawaban += " gol per pertandingan"

                if keterangan:
                    jawaban += f"\n\nKeterangan: {keterangan}"

                return jawaban

    return None


def _statistik_hasil(dataframe):
    hasil = dataframe[
        dataframe["HASIL"].astype(str).str.strip().str.upper().isin(
            ["W", "D", "L"]
        )
    ]

    menang = (
        hasil["HASIL"].astype(str).str.strip().str.upper() == "W"
    ).sum()

    seri = (
        hasil["HASIL"].astype(str).str.strip().str.upper() == "D"
    ).sum()

    kalah = (
        hasil["HASIL"].astype(str).str.strip().str.upper() == "L"
    ).sum()

    return menang, seri, kalah, len(hasil)


def _jawaban_rekor(judul, dataframe):
    menang, seri, kalah, total = _statistik_hasil(dataframe)

    return (
        f"### {judul}\n\n"
        f"- Menang: **{menang}**\n"
        f"- Seri: **{seri}**\n"
        f"- Kalah: **{kalah}**\n"
        f"- Total pertandingan valid: **{total}**"
    )


def jawaban_data_persib(pertanyaan, statistik, pertandingan):
    q = pertanyaan.lower().strip()

    pertanyaan_hasil = any(
        kata in q
        for kata in [
            "berapa kemenangan", "berapa kekalahan", "berapa hasil seri",
            "berapa jumlah kemenangan", "berapa jumlah kekalahan",
            "berapa jumlah seri"
        ]
    )

    if pertanyaan_hasil:
        hasil_ringkasan = statistik.get("Ringkasan")

        if hasil_ringkasan is not None:
            for metrik, kata in {
                "menang": ["menang", "kemenangan"],
                "seri": ["seri"],
                "kalah": ["kalah", "kekalahan"]
            }.items():
                if any(k in q for k in kata):
                    data = hasil_ringkasan[
                        hasil_ringkasan["metrik"].astype(str).str.lower()
                        == metrik
                    ]

                    if not data.empty:
                        return (
                            f"### Statistik Persib\n\n"
                            f"**{metrik.title()}: "
                            f"{_format_angka(data.iloc[0]['nilai'])}**"
                        )

    jawaban_ringkasan = _jawaban_ringkasan(q, statistik)

    if jawaban_ringkasan:
        return jawaban_ringkasan

    kata_pertandingan = [
        "pertandingan", "laga", "melawan", "lawan", "vs ",
        "hasil", "skor", "head to head", "rekor pertemuan"
    ]

    if any(kata in q for kata in kata_pertandingan):
        semua_tim = set(pertandingan["TUAN RUMAH"].astype(str))
        semua_tim.update(pertandingan["TAMU"].astype(str))

        nama_persib = {"persib", "persib bandung"}
        lawan_ditemukan = None

        for tim in sorted(semua_tim, key=len, reverse=True):
            tim_bersih = tim.strip()

            if (
                tim_bersih
                and tim_bersih.lower() not in nama_persib
                and tim_bersih.lower() in q
            ):
                lawan_ditemukan = tim_bersih
                break

        hasil = _filter_persib(pertandingan)
        musim = re.search(r"20\d{2}\s*/\s*20\d{2}", q)

        if musim:
            musim_teks = musim.group(0).replace(" ", "")
            hasil = hasil[
                hasil["MUSIM"].astype(str).str.replace(
                    " ", "", regex=False
                ) == musim_teks
            ]

        if lawan_ditemukan:
            hasil = hasil[
                hasil["TUAN RUMAH"].astype(str).str.strip().str.lower().eq(
                    lawan_ditemukan.lower()
                )
                | hasil["TAMU"].astype(str).str.strip().str.lower().eq(
                    lawan_ditemukan.lower()
                )
            ]

            if hasil.empty:
                return (
                    f"Belum ditemukan catatan pertandingan "
                    f"Persib melawan {lawan_ditemukan}."
                )

            jawaban = _jawaban_rekor(
                f"Rekor Persib vs {lawan_ditemukan}", hasil
            )

            jawaban += "\n\n"
            jawaban += _jawaban_tabel(
                "Riwayat Pertandingan",
                hasil[[
                    "MUSIM", "TGL", "TUAN RUMAH", "SKOR",
                    "TAMU", "HASIL", "KOMPETISI"
                ]],
                15
            )

            return jawaban

        if hasil.empty:
            return "Belum ditemukan data pertandingan Persib yang sesuai."

        if any(kata in q for kata in ["berapa", "jumlah", "total"]):
            return _jawaban_rekor("Statistik Pertandingan Persib", hasil)

        return _jawaban_tabel(
            "Data Pertandingan Persib",
            hasil[[
                "MUSIM", "TGL", "TUAN RUMAH", "SKOR",
                "TAMU", "HASIL", "KOMPETISI"
            ]].tail(10),
            10
        )

    if any(kata in q for kata in [
        "top scorer", "pencetak gol terbanyak",
        "pencetak gol", "siapa pencetak gol"
    ]):
        if any(kata in q for kata in [
            "2025", "2026", "musim ini", "musim 2025"
        ]):
            sheet = statistik.get("Top_Scorer_2025_26")
            judul = "Top Scorer Persib 2025/2026"
        else:
            sheet = statistik.get("Pencetak_Gol_Profesional")
            judul = "Pencetak Gol Persib Era Profesional"

        if sheet is not None:
            return _jawaban_tabel(judul, sheet, 10)

    if any(kata in q for kata in [
        "rivalitas", "head to head", "rekor pertemuan"
    ]):
        sheet = statistik.get("Rivalitas")

        if sheet is not None:
            for _, baris in sheet.iterrows():
                lawan = _teks(baris.get("lawan", ""))

                if lawan and lawan.lower() in q:
                    return (
                        f"### Rekor Persib vs {lawan}\n\n"
                        f"- Menang: **{_format_angka(baris.get('menang'))}**\n"
                        f"- Seri: **{_format_angka(baris.get('seri'))}**\n"
                        f"- Kalah: **{_format_angka(baris.get('kalah'))}**\n"
                        f"- Total pertandingan: "
                        f"**{_format_angka(baris.get('total_pertandingan'))}**"
                    )

            return _jawaban_tabel("Data Rivalitas Persib", sheet, 10)

    if any(kata in q for kata in ["kandang", "tandang", "home", "away"]):
        sheet = statistik.get("Kandang_Tandang")

        if sheet is not None:
            pilihan = sheet

            if "kandang" in q and "tandang" not in q:
                pilihan = sheet[
                    sheet["lokasi"].astype(str).str.lower() == "kandang"
                ]

            elif "tandang" in q and "kandang" not in q:
                pilihan = sheet[
                    sheet["lokasi"].astype(str).str.lower() == "tandang"
                ]

            return _jawaban_tabel(
                "Statistik Kandang dan Tandang Persib", pilihan, 5
            )

    if any(kata in q for kata in [
        "dekade", "1950-an", "1970-an", "1980-an", "1990-an"
    ]):
        sheet = statistik.get("Statistik_Dekade")

        if sheet is not None:
            for _, baris in sheet.iterrows():
                dekade = _teks(baris.get("dekade", "")).lower()

                if dekade and dekade in q:
                    return _jawaban_tabel(
                        "Statistik Persib per Dekade",
                        pd.DataFrame([baris]),
                        1
                    )

            return _jawaban_tabel("Statistik Persib per Dekade", sheet, 10)

    if any(kata in q for kata in ["hat-trick", "hattrick", "hat trick"]):
        sheet = statistik.get("Hat_trick")

        if sheet is not None:
            return _jawaban_tabel("Catatan Hat-trick Persib", sheet, 10)

    if any(kata in q for kata in [
        "skor terbanyak", "skor yang paling sering", "frekuensi skor"
    ]):
        sheet = statistik.get("Skor_Terbanyak")

        if sheet is not None:
            return _jawaban_tabel(
                "Frekuensi Skor Pertandingan Persib", sheet, 10
            )

    return None


def _ambil_periode_pelatih(teks_periode):
    teks_periode = str(teks_periode).lower()
    bagian_periode = re.split(r"[,;]", teks_periode)
    hasil = []
    tahun_sekarang = datetime.now().year

    for bagian in bagian_periode:
        tahun = re.findall(r"(?:19|20)\d{2}", bagian)

        if not tahun:
            continue

        angka = [int(x) for x in tahun]

        if len(angka) >= 2:
            awal = angka[0]
            akhir = angka[1]

            if "kini" in bagian or "sekarang" in bagian:
                akhir = tahun_sekarang

            hasil.append((awal, akhir))
        else:
            hasil.append((angka[0], angka[0]))

    return hasil


def _hitung_durasi_pelatih(teks_periode):
    periode = _ambil_periode_pelatih(teks_periode)

    if not periode:
        return None

    total = 0

    for awal, akhir in periode:
        if akhir >= awal:
            total += akhir - awal

    if total == 0:
        return None

    return total


def _statistik_pelatih(daftar_pelatih):
    negara = (
        daftar_pelatih["Negara"]
        .astype(str).str.strip().str.lower()
    )

    gelar = (
        daftar_pelatih["Gelar bersama Persib"]
        .astype(str).str.strip().str.lower()
    )

    total = len(daftar_pelatih)
    indonesia = negara.eq("indonesia").sum()

    negara_tidak_diketahui = negara.isin([
        "", "-", "nan", "none", "tidak diketahui"
    ]).sum()

    asing = total - indonesia - negara_tidak_diketahui

    peraih_gelar = (~gelar.isin([
        "", "-", "nan", "none", "belum tercatat"
    ])).sum()

    return {
        "total": total,
        "indonesia": int(indonesia),
        "asing": int(asing),
        "tidak_diketahui": int(negara_tidak_diketahui),
        "peraih_gelar": int(peraih_gelar)
    }


def jawaban_pelatih_persib(pertanyaan, daftar_pelatih, ringkasan=None):
    q = _normalisasi_teks(pertanyaan)

    if daftar_pelatih is None or daftar_pelatih.empty:
        return None

    def nilai(baris, kolom):
        return _teks(baris.get(kolom, ""))

    def profil_pelatih(baris):
        return (
            f"### Profil Pelatih Persib: {nilai(baris, 'Nama Pelatih')}\n\n"
            f"- Negara asal: **{nilai(baris, 'Negara')}**\n"
            f"- Periode di Persib: **{nilai(baris, 'Periode di Persib')}**\n"
            f"- Gelar bersama Persib: **{nilai(baris, 'Gelar bersama Persib')}**"
        )

    def cari_pelatih():
        for _, baris in daftar_pelatih.iterrows():
            nama = _normalisasi_teks(nilai(baris, "Nama Pelatih"))

            if nama and nama in q:
                return baris

        return None

    statistik_pelatih = _statistik_pelatih(daftar_pelatih)

    kata_saat_ini = [
        "sekarang",
        "saat ini",
        "terkini",
        "saat sekarang",
        "masa kini",
        "yang menjabat",
        "yang melatih sekarang"
    ]

    pertanyaan_pelatih_saat_ini = (
        "pelatih" in q or "coach" in q
    ) and any(kata in q for kata in kata_saat_ini)

    if pertanyaan_pelatih_saat_ini:
        for _, baris in daftar_pelatih.iterrows():
            periode = _normalisasi_teks(
                nilai(baris, "Periode di Persib")
            )

            if "kini" in periode or "sekarang" in periode:
                return (
                    f"### Pelatih Persib Saat Ini\n\n"
                    f"**{nilai(baris, 'Nama Pelatih')}**\n\n"
                    f"- Negara asal: **{nilai(baris, 'Negara')}**\n"
                    f"- Periode: **{nilai(baris, 'Periode di Persib')}**\n"
                    f"- Gelar: **{nilai(baris, 'Gelar bersama Persib')}**"
                )

        return "Data pelatih Persib saat ini belum tersedia dalam database."

    kata_durasi = [
        "berapa lama", "berapa tahun", "berapa bulan",
        "lama melatih", "durasi melatih", "masa kepelatihan",
        "sudah berapa lama", "berapa lama melatih"
    ]

    if any(kata in q for kata in kata_durasi):
        baris = cari_pelatih()

        if baris is not None:
            nama = nilai(baris, "Nama Pelatih")
            periode_teks = nilai(baris, "Periode di Persib")
            durasi = _hitung_durasi_pelatih(periode_teks)

            if durasi is None:
                return (
                    f"### Durasi Kepelatihan {nama}\n\n"
                    f"Periode: **{periode_teks}**\n\n"
                    "Durasi belum dapat dihitung dari data yang tersedia."
                )

            return (
                f"### Durasi Kepelatihan {nama}\n\n"
                f"- Periode: **{periode_teks}**\n"
                f"- Durasi akumulasi: **Sekitar {durasi} tahun**\n\n"
                "Perhitungan berdasarkan selisih tahun pada setiap "
                "periode yang tercatat dalam database."
            )

    kata_daftar = [
        "daftar pelatih", "semua pelatih", "seluruh pelatih",
        "sejarah pelatih", "pelatih sepanjang sejarah",
        "siapa saja pelatih", "siapa pelatih persib sepanjang sejarah"
    ]

    if any(kata in q for kata in kata_daftar):
        hasil = ["### Daftar Pelatih Persib Bandung\n"]

        for _, baris in daftar_pelatih.iterrows():
            hasil.append(
                f"{_format_angka(baris['No'])}. "
                f"**{nilai(baris, 'Nama Pelatih')}** "
                f"({nilai(baris, 'Negara')}) — "
                f"{nilai(baris, 'Periode di Persib')}\n"
                f"   Gelar: {nilai(baris, 'Gelar bersama Persib')}"
            )

        hasil.append(
            "\n*Keterangan: Daftar ini berdasarkan data pelatih "
            "yang tersedia dalam database chatbot.*"
        )

        return "\n\n".join(hasil)

    kata_peraih_gelar = [
        "pelatih peraih gelar", "pelatih yang memiliki gelar",
        "pelatih yang punya gelar", "pelatih yang membawa gelar",
        "pelatih yang meraih gelar", "berapa pelatih yang memiliki gelar",
        "berapa pelatih yang punya gelar", "daftar gelar pelatih",
        "pelatih dengan gelar", "siapa saja pelatih yang juara"
    ]

    if any(kata in q for kata in kata_peraih_gelar):
        hasil = []

        for _, baris in daftar_pelatih.iterrows():
            gelar = _normalisasi_teks(
                nilai(baris, "Gelar bersama Persib")
            )

            if gelar and gelar not in [
                "belum tercatat", "-", "nan", "none"
            ]:
                hasil.append(baris)

        jawaban = [
            "### Pelatih Persib dengan Catatan Gelar\n",
            f"Jumlah pelatih yang memiliki catatan gelar: **{len(hasil)} orang**.\n"
        ]

        for baris in hasil:
            jawaban.append(
                f"- **{nilai(baris, 'Nama Pelatih')}**: "
                f"{nilai(baris, 'Gelar bersama Persib')}"
            )

        return "\n".join(jawaban)

    kata_ringkasan = [
        "total pelatih", "berapa pelatih", "jumlah pelatih",
        "ringkasan pelatih", "statistik pelatih"
    ]

    if any(kata in q for kata in kata_ringkasan):
        if "pelatih indonesia" in q:
            hasil = daftar_pelatih[
                daftar_pelatih["Negara"].astype(str).str.strip().str.lower()
                == "indonesia"
            ]

            nama_pelatih = [
                nilai(baris, "Nama Pelatih")
                for _, baris in hasil.iterrows()
            ]

            return (
                f"### Pelatih Persib Asal Indonesia\n\n"
                f"Jumlah: **{len(hasil)} orang**\n\n"
                + "\n".join(f"- {nama}" for nama in nama_pelatih)
            )

        if "pelatih asing" in q:
            hasil = daftar_pelatih[
                ~daftar_pelatih["Negara"].astype(str).str.strip().str.lower()
                .isin([
                    "indonesia", "", "-", "nan", "none", "tidak diketahui"
                ])
            ]

            nama_pelatih = [
                f"{nilai(baris, 'Nama Pelatih')} "
                f"({nilai(baris, 'Negara')})"
                for _, baris in hasil.iterrows()
            ]

            return (
                f"### Pelatih Persib Asing\n\n"
                f"Jumlah: **{len(hasil)} orang**\n\n"
                + "\n".join(f"- {nama}" for nama in nama_pelatih)
            )

        return (
            "### Ringkasan Data Pelatih Persib\n\n"
            f"- Total pelatih: **{statistik_pelatih['total']} orang**\n"
            f"- Pelatih Indonesia: **{statistik_pelatih['indonesia']} orang**\n"
            f"- Pelatih asing: **{statistik_pelatih['asing']} orang**\n"
            f"- Negara tidak diketahui: "
            f"**{statistik_pelatih['tidak_diketahui']} orang**\n"
            f"- Pelatih peraih gelar: "
            f"**{statistik_pelatih['peraih_gelar']} orang**"
        )

    tahun = re.search(r"\b(?:19|20)\d{2}\b", q)

    if tahun and any(kata in q for kata in [
        "pelatih", "melatih", "kepelatihan"
    ]):
        tahun_dicari = int(tahun.group())
        hasil = []

        for _, baris in daftar_pelatih.iterrows():
            periode = nilai(baris, "Periode di Persib")

            for awal, akhir in _ambil_periode_pelatih(periode):
                if awal <= tahun_dicari <= akhir:
                    hasil.append(baris)
                    break

        if hasil:
            jawaban = [f"### Pelatih Persib pada Tahun {tahun_dicari}\n"]

            for baris in hasil:
                jawaban.append(
                    f"- **{nilai(baris, 'Nama Pelatih')}** "
                    f"({nilai(baris, 'Negara')}) — "
                    f"{nilai(baris, 'Periode di Persib')}"
                )

            jawaban.append(
                "\n*Keterangan: Periode dan peran mengikuti "
                "keterangan yang tercatat dalam database.*"
            )

            return "\n".join(jawaban)

        return f"Tidak ditemukan data pelatih Persib pada tahun {tahun_dicari}."

    baris = cari_pelatih()

    if baris is not None:
        if any(kata in q for kata in ["gelar", "trofi", "juara"]):
            return (
                f"### Gelar {nilai(baris, 'Nama Pelatih')} bersama Persib\n\n"
                f"**{nilai(baris, 'Gelar bersama Persib')}**"
            )

        return profil_pelatih(baris)

    if any(kata in q for kata in [
        "pelatih persib",
        "pelatih",
        "coach persib",
        "coach"
    ]):
        hasil = ["### Informasi Pelatih Persib Bandung\n"]

        for _, baris in daftar_pelatih.iterrows():
            hasil.append(
                f"- **{nilai(baris, 'Nama Pelatih')}** "
                f"({nilai(baris, 'Negara')}) — "
                f"{nilai(baris, 'Periode di Persib')}"
            )

        hasil.append(
            "\nUntuk informasi lebih spesifik, tanyakan nama pelatih, "
            "periode kepelatihan, negara asal, atau gelar bersama Persib."
        )

        return "\n".join(hasil)

    return None


def _normalisasi_musim(musim):
    teks = re.sub(r"\s+", "", str(musim)).lower()

    pola = re.fullmatch(r"((?:19|20)\d{2})/(\d{2}|(?:19|20)\d{2})", teks)

    if pola:
        awal = pola.group(1)
        akhir = pola.group(2)

        if len(akhir) == 2:
            akhir = awal[:2] + akhir

        return f"{awal}/{akhir}"

    return teks


def _cari_musim_trofi(pertanyaan):
    cocok = re.search(
        r"\b(?:19|20)\d{2}\s*/\s*(?:(?:19|20)?\d{2})\b",
        pertanyaan
    )

    if cocok:
        return _normalisasi_musim(cocok.group(0))

    return None


def _cari_pelatih_berdasarkan_tahun(tahun, daftar_pelatih):
    if daftar_pelatih is None or daftar_pelatih.empty:
        return []

    hasil = []

    for _, baris in daftar_pelatih.iterrows():
        periode = _teks(baris.get("Periode di Persib", ""))

        for awal, akhir in _ambil_periode_pelatih(periode):
            if awal <= tahun <= akhir:
                hasil.append(baris)
                break

    return hasil


def jawaban_trofi_persib(
    pertanyaan,
    daftar_trofi,
    daftar_pelatih=None
):
    q = _normalisasi_teks(pertanyaan)

    if daftar_trofi is None or daftar_trofi.empty:
        return None

    def nilai(baris, kolom):
        return _teks(baris.get(kolom, ""))

    kata_trofi = [
        "trofi", "gelar juara", "gelar", "juara",
        "sejarah juara", "sejarah gelar", "prestasi",
        "pencapaian", "kompetisi", "perserikatan",
        "kapan persib juara", "daftar juara"
    ]

    musim_normal = _cari_musim_trofi(q)

    pertanyaan_pelatih = any(kata in q for kata in [
        "pelatih", "siapa pelatih", "yang melatih"
    ])

    if not any(kata in q for kata in kata_trofi) and not musim_normal:
        return None

    hasil = daftar_trofi.copy()

    hasil["_status_juara"] = (
        hasil["Klasemen Persib"]
        .astype(str)
        .apply(_normalisasi_teks)
    )

    data_juara = hasil[
        hasil["_status_juara"].isin([
            "juara",
            "peringkat 1"
        ])
    ].copy()

    if musim_normal:
        hasil["_musim_normal"] = hasil["Musim"].apply(
            _normalisasi_musim
        )

        hasil_musim = hasil[
            hasil["_musim_normal"] == musim_normal
        ]

        if hasil_musim.empty:
            return (
                f"Belum ditemukan catatan kompetisi Persib "
                f"pada musim {musim_normal}."
            )

        baris = hasil_musim.iloc[0]

        jawaban = (
            f"### Catatan Persib Musim {nilai(baris, 'Musim')}\n\n"
            f"- Era: **{nilai(baris, 'Era')}**\n"
            f"- Kompetisi: **{nilai(baris, 'Kompetisi')}**\n"
            f"- Juara: **{nilai(baris, 'Juara')}**\n"
            f"- Klasemen Persib: **{nilai(baris, 'Klasemen Persib')}**\n"
            f"- Keterangan: {nilai(baris, 'Keterangan')}"
        )

        if pertanyaan_pelatih:
            tahun = int(musim_normal[:4])
            pelatih = _cari_pelatih_berdasarkan_tahun(
                tahun,
                daftar_pelatih
            )

            if pelatih:
                jawaban += "\n\n### Catatan Pelatih pada Tahun Tersebut\n\n"

                for data_pelatih in pelatih:
                    jawaban += (
                        f"- **{nilai(data_pelatih, 'Nama Pelatih')}** "
                        f"({nilai(data_pelatih, 'Negara')}) — "
                        f"{nilai(data_pelatih, 'Periode di Persib')}\n"
                    )

                jawaban += (
                    "\nNama di atas diambil dari periode kepelatihan "
                    "yang tercatat dalam database. Peran khusus saat "
                    "meraih gelar perlu dikonfirmasi dari sumber sejarah."
                )
            else:
                jawaban += (
                    "\n\nData pelatih untuk tahun tersebut belum "
                    "ditemukan dalam database pelatih."
                )

        return jawaban

    kompetisi_dicari = None

    daftar_kompetisi = [
        "perserikatan",
        "liga indonesia",
        "divisi utama",
        "liga 1",
        "bri liga 1",
        "indonesia super league",
        "isl"
    ]

    for kompetisi in daftar_kompetisi:
        if kompetisi in q:
            kompetisi_dicari = kompetisi
            break

    if kompetisi_dicari:
        hasil = hasil[
            hasil.apply(
                lambda baris: kompetisi_dicari in _normalisasi_teks(
                    nilai(baris, "Era") + " " +
                    nilai(baris, "Kompetisi")
                ),
                axis=1
            )
        ]

        data_juara = data_juara[
            data_juara.apply(
                lambda baris: kompetisi_dicari in _normalisasi_teks(
                    nilai(baris, "Era") + " " +
                    nilai(baris, "Kompetisi")
                ),
                axis=1
            )
        ]

        if hasil.empty:
            return (
                f"Belum ditemukan catatan Persib untuk "
                f"kompetisi {kompetisi_dicari.title()}."
            )

    kata_jumlah = [
        "berapa jumlah", "berapa kali", "berapa gelar",
        "berapa trofi", "total gelar", "total trofi",
        "jumlah gelar", "jumlah trofi", "ada berapa trofi",
        "ada berapa gelar"
    ]

    if any(kata in q for kata in kata_jumlah):
        return (
            "### Jumlah Gelar Juara Persib\n\n"
            f"Persib memiliki **{len(data_juara)} catatan gelar juara** "
            "berdasarkan database yang tersedia.\n\n"
            "Jumlah tersebut dihitung dari kompetisi dengan status "
            "**Juara** atau **Peringkat 1** pada kolom Klasemen Persib.\n\n"
            "_Perhitungan mengikuti data dalam file "
            "data_trofi_persib.xlsx._"
        )

    hasil = hasil.sort_values(
        by="No",
        ascending=False,
        na_position="last"
    )

    jawaban = ["### Sejarah Gelar dan Catatan Kompetisi Persib Bandung\n"]

    for _, baris in hasil.iterrows():
        jawaban.append(
            f"**{nilai(baris, 'Musim')} — {nilai(baris, 'Era')}**\n\n"
            f"- Kompetisi: {nilai(baris, 'Kompetisi')}\n"
            f"- Juara: {nilai(baris, 'Juara')}\n"
            f"- Klasemen Persib: {nilai(baris, 'Klasemen Persib')}\n"
            f"- Keterangan: {nilai(baris, 'Keterangan')}"
        )

    jawaban.append(
        "\n_Data ditampilkan berdasarkan catatan yang tersedia "
        "dalam file data_trofi_persib.xlsx._"
    )

    return "\n\n".join(jawaban)


def _deteksi_pemain(pertanyaan, daftar_pemain):
    q = _normalisasi_teks(pertanyaan)

    pemain_terpilih = None
    panjang_nama = 0

    for _, baris in daftar_pemain.iterrows():
        nama = _normalisasi_teks(baris["Nama"])

        if nama and nama in q and len(nama) > panjang_nama:
            pemain_terpilih = baris
            panjang_nama = len(nama)

    return pemain_terpilih


def _adalah_penjaga_gawang(baris):
    posisi = _normalisasi_teks(baris.get("Posisi", ""))
    kode = _normalisasi_teks(baris.get("Kode Posisi", ""))

    return (
        posisi in ["gk", "goalkeeper", "penjaga gawang", "kiper"]
        or kode == "gk"
    )


def _jawaban_profil_pemain(baris):
    nama = _teks(baris["Nama"])
    nomor = _format_statistik_pemain(baris["Nomor Punggung"])

    posisi = _teks(baris["Posisi"])
    musim = _teks(baris["Musim"])
    status = _teks(baris["Status"])
    klub_pinjaman = _teks(baris["Klub Pinjaman"])

    jawaban = (
        f"### Profil Pemain: {nama}\n\n"
        f"- Nomor punggung: **{nomor}**\n"
        f"- Posisi: **{posisi}**\n"
        f"- Musim: **{musim}**\n"
        f"- Nilai pasar: **{_format_nilai_pasar(baris['Nilai Pasar (Rp)'])}**\n"
        f"- Penampilan: **{_format_statistik_pemain(baris['Penampilan'])}**\n"
        f"- Menit bermain: **{_format_statistik_pemain(baris['Menit Bermain'])}**\n"
        f"- Gol: **{_format_statistik_pemain(baris['Gol'])}**\n"
        f"- Assist: **{_format_statistik_pemain(baris['Assist'])}**"
    )

    if _adalah_penjaga_gawang(baris):
        jawaban += (
            f"\n- Clean sheet: **"
            f"{_format_statistik_pemain(baris['Clean Sheet'])}**"
        )

    if status:
        jawaban += f"\n- Status: **{status}**"

    if klub_pinjaman and klub_pinjaman != "-":
        jawaban += f"\n- Klub pinjaman: **{klub_pinjaman}**"

    return jawaban


def _jawaban_peringkat_pemain(
    judul,
    daftar,
    kolom,
    batas=10,
    satuan=""
):
    if daftar.empty:
        return "Belum ditemukan data pemain yang sesuai."

    hasil = daftar.sort_values(
        by=kolom,
        ascending=False,
        na_position="last"
    ).head(batas)

    jawaban = [f"### {judul}\n"]

    for nomor, (_, baris) in enumerate(hasil.iterrows(), start=1):
        nama = _teks(baris["Nama"])

        if kolom == "_nilai_pasar_juta":
            nilai = _format_nilai_pasar(baris["Nilai Pasar (Rp)"])
        else:
            nilai = _format_statistik_pemain(baris[kolom])

        jawaban.append(
            f"{nomor}. **{nama}** — {nilai} {satuan}".strip()
        )

    return "\n".join(jawaban)


def jawaban_pemain_persib(pertanyaan, daftar_pemain):
    if daftar_pemain is None or daftar_pemain.empty:
        return None

    q = _normalisasi_teks(pertanyaan)

    musim = _teks(daftar_pemain["Musim"].iloc[0])

    pemain = _deteksi_pemain(q, daftar_pemain)

    if pemain is not None:
        return _jawaban_profil_pemain(pemain)

    if any(kata in q for kata in [
        "pemain pinjaman",
        "daftar pemain pinjaman",
        "siapa saja yang dipinjamkan",
        "pemain yang dipinjamkan"
    ]):
        klub = daftar_pemain["Klub Pinjaman"].astype(str).str.strip()
        status = daftar_pemain["Status"].astype(str).str.lower()

        pinjaman = daftar_pemain[
            (
                klub.str.lower().isin(["", "-", "nan", "none"]) == False
            )
            |
            status.str.contains("pinjam", na=False)
        ]

        if pinjaman.empty:
            return "Tidak ditemukan pemain pinjaman dalam database."

        jawaban = [
            f"### Daftar Pemain Pinjaman Persib {musim}\n"
        ]

        for _, baris in pinjaman.iterrows():
            nama = _teks(baris["Nama"])
            klub = _teks(baris["Klub Pinjaman"])
            posisi = _teks(baris["Posisi"])

            jawaban.append(
                f"- **{nama}** — {posisi} — Klub: {klub}"
            )

        return "\n".join(jawaban)

    if any(kata in q for kata in [
        "top scorer",
        "pencetak gol terbanyak",
        "gol terbanyak",
        "siapa paling banyak mencetak gol"
    ]):
        return _jawaban_peringkat_pemain(
            f"Top Scorer Persib {musim}",
            daftar_pemain,
            "Gol",
            10,
            "gol"
        )

    if any(kata in q for kata in [
        "assist terbanyak",
        "top assist",
        "pemberi assist terbanyak",
        "assist paling banyak"
    ]):
        return _jawaban_peringkat_pemain(
            f"Top Assist Persib {musim}",
            daftar_pemain,
            "Assist",
            10,
            "assist"
        )

    if any(kata in q for kata in [
        "nilai pasar tertinggi",
        "pemain termahal",
        "paling mahal",
        "market value tertinggi",
        "nilai pasar paling tinggi"
    ]):
        return _jawaban_peringkat_pemain(
            f"Pemain dengan Nilai Pasar Tertinggi {musim}",
            daftar_pemain,
            "_nilai_pasar_juta",
            10
        )

    if any(kata in q for kata in [
        "clean sheet terbanyak",
        "clean sheet tertinggi",
        "penjaga gawang terbaik",
        "kiper terbaik"
    ]):
        penjaga_gawang = daftar_pemain[
            daftar_pemain.apply(_adalah_penjaga_gawang, axis=1)
        ].copy()

        return _jawaban_peringkat_pemain(
            f"Clean Sheet Penjaga Gawang Persib {musim}",
            penjaga_gawang,
            "Clean Sheet",
            10,
            "clean sheet"
        )

    if any(kata in q for kata in [
        "penampilan terbanyak",
        "paling banyak bermain",
        "pemain paling sering bermain",
        "jumlah penampilan tertinggi"
    ]):
        return _jawaban_peringkat_pemain(
            f"Pemain dengan Penampilan Terbanyak {musim}",
            daftar_pemain,
            "Penampilan",
            10,
            "penampilan"
        )

    if any(kata in q for kata in [
        "menit bermain terbanyak",
        "menit terbanyak",
        "paling lama bermain",
        "waktu bermain terbanyak"
    ]):
        return _jawaban_peringkat_pemain(
            f"Pemain dengan Menit Bermain Terbanyak {musim}",
            daftar_pemain,
            "Menit Bermain",
            10,
            "menit"
        )

    if any(kata in q for kata in [
        "berapa pemain",
        "jumlah pemain",
        "total pemain",
        "ada berapa pemain"
    ]):
        return (
            f"### Jumlah Pemain Persib {musim}\n\n"
            f"Total pemain yang tercatat dalam database: "
            f"**{len(daftar_pemain)} pemain**."
        )

    if any(kata in q for kata in [
        "daftar pemain",
        "skuad persib",
        "squad persib",
        "semua pemain",
        "seluruh pemain"
    ]):
        jawaban = [f"### Daftar Pemain Persib {musim}\n"]

        for _, baris in daftar_pemain.iterrows():
            jawaban.append(
                f"- **{_teks(baris['Nama'])}** — "
                f"{_teks(baris['Posisi'])} "
                f"(Nomor {_format_statistik_pemain(baris['Nomor Punggung'])})"
            )

        return "\n".join(jawaban)

    kata_pemain = [
        "pemain",
        "skuad",
        "squad",
        "footballer",
        "nomor punggung",
        "nomor jersey"
    ]

    kata_statistik = [
        "gol",
        "assist",
        "penampilan",
        "menit bermain",
        "clean sheet",
        "nilai pasar",
        "market value",
        "top scorer",
        "pencetak gol",
        "pemain termahal",
        "paling mahal",
        "termahal",
        "pemain terbanyak"
    ]

    if any(kata in q for kata in kata_statistik):
        return (
            "Pertanyaan statistik pemain belum dapat dikenali. "
            "Coba tanyakan nama pemain atau gunakan kata kunci "
            "seperti top scorer, top assist, nilai pasar, "
            "penampilan, menit bermain, atau clean sheet."
        )

    if any(kata in q for kata in kata_pemain):
        return (
            f"Database berisi **{len(daftar_pemain)} pemain** "
            f"Persib musim {musim}. Lu bisa menanyakan profil "
            "pemain, nomor punggung, nilai pasar, statistik, "
            "atau daftar pemain pinjaman."
        )

    return None
