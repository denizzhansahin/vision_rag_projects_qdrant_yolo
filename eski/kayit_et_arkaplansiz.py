import os
import cv2
from ultralytics import YOLO
from sentence_transformers import SentenceTransformer
from qdrant_client import QdrantClient
from qdrant_client.models import Distance, VectorParams, PointStruct
from PIL import Image
import numpy as np

# --- AYARLAR ---
KLASOR_YOLU = "nesne_resimleri"
COLLECTION_NAME = "nesne_resimleri"

def main():
    print("1. Modeller Yükleniyor...")
    # Hem YOLO (kesmek için) hem CLIP (vektör için) yüklüyoruz
    yolo = YOLO('yolov8n.pt') 
    encoder = SentenceTransformer('clip-ViT-B-32') 
    
    client = QdrantClient(url="http://localhost:6333")

    # Koleksiyonu sıfırla
    if client.collection_exists(COLLECTION_NAME):
        client.delete_collection(COLLECTION_NAME)
    
    client.create_collection(
        collection_name=COLLECTION_NAME,
        vectors_config=VectorParams(size=512, distance=Distance.COSINE),
    )
    print("Veritabanı hazırlandı.")

    points = []
    idx = 0

    print("2. Resimler İşleniyor ve Otomatik Kırpılıyor...")

    for marka_model in os.listdir(KLASOR_YOLU):
        model_klasoru = os.path.join(KLASOR_YOLU, marka_model)
        
        if os.path.isdir(model_klasoru):
            for dosya in os.listdir(model_klasoru):
                if dosya.lower().endswith(('.png', '.jpg', '.jpeg')):
                    resim_yolu = os.path.join(model_klasoru, dosya)
                    
                    # --- KRİTİK BÖLÜM: OTOMATİK KIRPMA ---
                    try:
                        # 1. Resmi OpenCV ile oku
                        frame = cv2.imread(resim_yolu)
                        if frame is None: continue

                        # 2. YOLO ile saati bul
                        results = yolo(frame, classes=[74], verbose=False) # 74: Clock
                        
                        saat_bulundu = False
                        
                        # En büyük saati al (Resimde birden fazla saat varsa en büyüğü referanstır)
                        best_box = None
                        max_area = 0

                        for r in results:
                            for box in r.boxes:
                                x1, y1, x2, y2 = map(int, box.xyxy[0])
                                area = (x2 - x1) * (y2 - y1)
                                if area > max_area:
                                    max_area = area
                                    best_box = (x1, y1, x2, y2)

                        # 3. Eğer saat bulunduysa KES, bulunamadıysa RESMİN TAMAMINI AL
                        if best_box:
                            x1, y1, x2, y2 = best_box
                            # Kenarlardan biraz pay bırakmak (padding) iyidir
                            h, w, _ = frame.shape
                            x1 = max(0, x1 - 10)
                            y1 = max(0, y1 - 10)
                            x2 = min(w, x2 + 10)
                            y2 = min(h, y2 + 10)
                            
                            crop = frame[y1:y2, x1:x2]
                            # BGR -> RGB (OpenCV to PIL)
                            img_pil = Image.fromarray(cv2.cvtColor(crop, cv2.COLOR_BGR2RGB))
                            islem_tipi = "KIRPİLDİ"
                        else:
                            # YOLO saat bulamadıysa mecburen tüm resmi al
                            img_pil = Image.open(resim_yolu)
                            islem_tipi = "TAM_RESIM"

                        # 4. Vektöre Çevir
                        vector = encoder.encode(img_pil).tolist()
                        
                        points.append(PointStruct(
                            id=idx,
                            vector=vector,
                            payload={"marka_model": marka_model, "dosya": dosya}
                        ))
                        print(f"[{islem_tipi}] Kayıt: {marka_model} - {dosya}")
                        idx += 1

                    except Exception as e:
                        print(f"Hata: {dosya} - {e}")

    # Kaydet
    if points:
        client.upsert(collection_name=COLLECTION_NAME, points=points)
        print(f"\nİşlem Tamam! {len(points)} vektör kaydedildi.")

if __name__ == "__main__":
    main()