
import json
import random

with open("intents_persib.json", "r", encoding="utf-8") as file:
    data_persib = json.load(file)

with open("dataset_oos.json", "r", encoding="utf-8") as file:
    data_oos = json.load(file)

data = []

for intent in data_persib["intents"]:
    for pattern in intent["patterns"]:
        data.append({
            "text": pattern,
            "label": "in_scope"
        })

data = random.sample(data, 100)

data.extend(data_oos["data"])

random.seed(42)
random.shuffle(data)

with open("dataset_deteksi_topik.json", "w", encoding="utf-8") as file:
    json.dump({"data": data}, file, ensure_ascii=False, indent=4)

print("Dataset berhasil dibuat!")
print("Total data:", len(data))
print("In-Scope:", sum(1 for item in data if item["label"] == "in_scope"))
print("Out-of-Scope:", sum(1 for item in data if item["label"] == "out_of_scope"))
