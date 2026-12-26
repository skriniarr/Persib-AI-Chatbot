import json
import pandas as pd

with open("data_pemain.json", "r", encoding="utf-8") as file:
    data = json.load(file)

df = pd.DataFrame(data["pemain"])
df.insert(0, "musim", data["musim"])

df.to_excel("data_pemain.xlsx", index=False)

print("Dataset berhasil dibuat!")
print("Jumlah pemain:", len(df))
print(df.to_string(index=False))