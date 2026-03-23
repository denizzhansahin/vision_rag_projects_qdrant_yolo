import os
from sentence_transformers import SentenceTransformer
from qdrant_client import QdrantClient
from qdrant_client.models import Distance, VectorParams, PointStruct
from PIL import Image

# --- AYARLAR ---
KLASOR_YOLU = "nesne_resimleri"
COLLECTION_NAME = "nesne_resimleri"

def main():
    # 1. Bağlantıları Kur
    print("Modeller yükleniyor...")
    # Görüntüden vektör çıkaran model (CLIP)
    encoder = SentenceTransformer('clip-ViT-B-32') 
    
    # Docker'daki veritabanına bağlan
    client = QdrantClient(url="http://localhost:6333")

    # 2. Koleksiyonu (Tabloyu) Oluştur
    # Eğer daha önce varsa silip sıfırdan kuralım (Temiz başlangıç)
    if client.collection_exists(COLLECTION_NAME):
        client.delete_collection(COLLECTION_NAME)
    
    client.create_collection(
        collection_name=COLLECTION_NAME,
        vectors_config=VectorParams(size=512, distance=Distance.COSINE),
    )
    print(f"'{COLLECTION_NAME}' koleksiyonu Docker üzerinde oluşturuldu.")

    # 3. Resimleri İşle ve Yükle
    points = []
    idx = 0 # Her vektör için benzersiz bir sayısal ID lazım

    for marka_model in os.listdir(KLASOR_YOLU):
        model_klasoru = os.path.join(KLASOR_YOLU, marka_model)
        
        if os.path.isdir(model_klasoru):
            for dosya in os.listdir(model_klasoru):
                if dosya.lower().endswith(('.png', '.jpg', '.jpeg')):
                    resim_yolu = os.path.join(model_klasoru, dosya)
                    
                    try:
                        # Görüntüyü yükle ve vektöre çevir
                        img = Image.open(resim_yolu)
                        vector = encoder.encode(img).tolist()
                        
                        # Qdrant için veri paketi hazırla
                        points.append(PointStruct(
                            id=idx,
                            vector=vector,
                            payload={"marka_model": marka_model, "dosya": dosya}
                        ))
                        print(f"Kayıt: {marka_model} - {dosya}")
                        idx += 1
                    except Exception as e:
                        print(f"Hata: {resim_yolu} işlenemedi. {e}")

    # 4. Toplu Kayıt (Upsert)
    if points:
        client.upsert(
            collection_name=COLLECTION_NAME,
            wait=True,
            points=points
        )
        print(f"\nBaşarılı! Toplam {len(points)} adet saat vektörü Qdrant'a yüklendi.")
    else:
        print("Hiç resim bulunamadı!")

if __name__ == "__main__":
    main()
    