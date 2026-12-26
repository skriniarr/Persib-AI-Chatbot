
from knowledge_retrieval import KnowledgeRetrieval

knowledge = KnowledgeRetrieval()

pertanyaan = [
    "Mengapa Julio Cesar absen?",
    "Bagaimana hasil pertandingan Persib melawan Arema?",
    "Siapa pelatih Persib Bandung?",
    "Bagaimana posisi Persib di klasemen?",
    "Siapa pemain Persib yang dipinjamkan?"
]

for tanya in pertanyaan:
    print("\n================================")
    print("PERTANYAAN:", tanya)
    print("================================")

    hasil = knowledge.cari_artikel(tanya)

    if hasil:
        for artikel in hasil:
            print("\nJudul:", artikel["judul"])
            print("Skor:", round(artikel["skor"], 4))
            print("Tanggal:", artikel["tanggal"])
            print("Konten:", artikel["konten"][:300])
            print("URL:", artikel["url"])
    else:
        print("Tidak ditemukan artikel yang relevan.")
