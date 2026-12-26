
import json
from collections import Counter

with open("dataset_deteksi_topik.json", "r", encoding="utf-8") as file:
    data = json.load(file)["data"]

teks = [item["text"].strip().lower() for item in data]
label = [item["label"] for item in data]

print("PEMERIKSAAN DATASET DETEKSI TOPIK")
print("=" * 45)
print("Total data:", len(data))
print("Jumlah duplikat:", len(teks) - len(set(teks)))

print("\nDistribusi label:")

for nama, jumlah in Counter(label).items():
    print(f"{nama}: {jumlah}")

print("\nData kosong:", sum(1 for item in data if not item["text"].strip()))
print("Label tidak valid:", sum(1 for item in data if item["label"] not in ["in_scope", "out_of_scope"]))
