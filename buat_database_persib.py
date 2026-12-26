
import pandas as pd
import os

file_berita = "hasil_scraping_persib.csv"
file_pemain = "data_pemain.xlsx"
file_output = "database_persib.xlsx"

if not os.path.exists(file_berita):
    raise FileNotFoundError(file_berita)

if not os.path.exists(file_pemain):
    raise FileNotFoundError(file_pemain)

df_berita = pd.read_csv(file_berita)
df_pemain = pd.read_excel(file_pemain)

df_berita = df_berita.drop_duplicates(subset=["url"])
df_pemain = df_pemain.drop_duplicates(subset=["nama"])

with pd.ExcelWriter(file_output, engine="openpyxl") as writer:
    df_berita.to_excel(
        writer,
        sheet_name="berita",
        index=False
    )

    df_pemain.to_excel(
        writer,
        sheet_name="pemain",
        index=False
    )

print("================================")
print("DATABASE PERSIB BERHASIL DIBUAT")
print("================================")
print("Jumlah berita:", len(df_berita))
print("Jumlah pemain:", len(df_pemain))
print("File:", file_output)
print("Sheet: berita, pemain")
