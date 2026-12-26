
from knowledge_retrieval import KnowledgeRetrieval

knowledge = KnowledgeRetrieval()

hasil = knowledge.cari_pemain_dipinjamkan()

print("================================")
print("DATA PEMAIN PERSIB DIPINJAMKAN")
print("================================")

for pemain in hasil:
    print(
        pemain["nama"],
        "|",
        pemain["posisi"],
        "|",
        pemain["klub_pinjaman"]
    )

print("Jumlah pemain dipinjamkan:", len(hasil))
