
import json

with open("data_pemain.json", "r", encoding="utf-8") as file:
    data = json.load(file)

for pemain in data["pemain"]:
    if pemain.get("status") == "dipinjamkan":
        print(
            pemain["nama"],
            "|",
            pemain["kode_posisi"],
            "|",
            pemain.get("klub_pinjaman")
        )

print("Jumlah pemain dipinjamkan:", sum(
    1 for pemain in data["pemain"]
    if pemain.get("status") == "dipinjamkan"
))
