import os
import torch
import uuid  # YENİ: Benzersiz kimlik oluşturucu
from sentence_transformers import SentenceTransformer
from qdrant_client import QdrantClient
from qdrant_client.models import Distance, VectorParams, PointStruct
from PIL import Image

# --- AYARLAR ---
ONAYLI_KLASOR = "onay_bekleyenler" 
COLLECTION_NAME = "nesne_resimleri"

def main():
    print("--- ADIM 2: VERİTABANI GÜNCELLEME (EKLEME MODU) ---")
    
    # M4 GPU (MPS) Kontrolü
    device = 'mps' if torch.backends.mps.is_available() else 'cpu'
    print(f"İşlemci Modu: {device.upper()}")

    # Modeli Yükle
    encoder = SentenceTransformer('clip-ViT-B-32', device=device)
    
    # Qdrant Bağlantısı
    try:
        client = QdrantClient(url="http://localhost:6333")
    except:
        print("HATA: Docker çalışmıyor!")
        return

    # --- KRİTİK DEĞİŞİKLİK: SİLME YOK, KONTROL VAR ---
    if not client.collection_exists(COLLECTION_NAME):
        print(f"Bilgi: '{COLLECTION_NAME}' koleksiyonu yok, yeni oluşturuluyor...")
        client.create_collection(
            collection_name=COLLECTION_NAME,
            vectors_config=VectorParams(size=512, distance=Distance.COSINE),
        )
    else:
        print(f"Bilgi: '{COLLECTION_NAME}' koleksiyonu bulundu. Yeni veriler üzerine eklenecek.")
    
    points = []
    
    # İstatistik için sayaç
    eklenen_sayisi = 0

    # Onaylı klasörü gez
    for marka_model in os.listdir(ONAYLI_KLASOR):
        klasor_yolu = os.path.join(ONAYLI_KLASOR, marka_model)
        
        if os.path.isdir(klasor_yolu):
            print(f"> İşleniyor: {marka_model}...")
            
            for dosya in os.listdir(klasor_yolu):
                if dosya.lower().endswith(('.jpg', '.png', '.jpeg')):
                    resim_path = os.path.join(klasor_yolu, dosya)
                    
                    try:
                        img = Image.open(resim_path)
                        vector = encoder.encode(img).tolist()
                        
                        # --- ID OLUŞTURMA (UUID) ---
                        # Her resim için eşsiz bir ID (örn: 'a1b2-c3d4-e5f6...')
                        point_id = str(uuid.uuid4())
                        
                        points.append(PointStruct(
                            id=point_id,  # Artık 0,1,2 değil, UUID kullanıyoruz
                            vector=vector,
                            payload={
                                "marka_model": marka_model,
                                "dosya_adi": dosya,
                                "yukleme_zamani": "yeni" # İsterseniz tarih atabilirsiniz
                            }
                        ))
                        eklenen_sayisi += 1
                        
                    except Exception as e:
                        print(f"Hata ({dosya}): {e}")

    # Toplu Kayıt (Batch Upload)
    if points:
        client.upsert(
            collection_name=COLLECTION_NAME,
            points=points
        )
        print(f"\n✅ BAŞARILI! {eklenen_sayisi} yeni fotoğraf veritabanına eklendi.")
        print("Eski veriler korundu, yeniler üzerine yazıldı.")
    else:
        print("⚠️ Klasör boş veya yeni resim bulunamadı.")

if __name__ == "__main__":
    main()