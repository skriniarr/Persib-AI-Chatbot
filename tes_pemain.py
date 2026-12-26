from knowledge_retrieval import KnowledgeRetrieval

k = KnowledgeRetrieval()
hasil = k.cari_pemain_dipinjamkan()

print("DAFTAR PEMAIN DIPINJAMKAN:")

for p in hasil:
    print(p["nama"], "|", p["posisi"], "|", p["klub_pinjaman"])