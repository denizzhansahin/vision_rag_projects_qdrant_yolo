import cv2
import torch
import numpy as np
from ultralytics import YOLO
from sentence_transformers import SentenceTransformer
from qdrant_client import QdrantClient
from PIL import Image

# --- AYARLAR ---
COLLECTION_NAME = "nesne_resimleri"
BENZERLIK_SKORU = 0.60  # 0.60 ve üzeri ise kabul et

def main():
    print("--- TEST MODU BAŞLATILIYOR (M4 OPTİMİZE) ---")
    
    # 1. Donanım Hızlandırma Kontrolü (Apple Silicon için MPS)
    device = 'mps' if torch.backends.mps.is_available() else 'cpu'
    print(f"Kullanılan İşlem Birimi: {device.upper()}")

    # 2. Modelleri Yükle
    # YOLO zaten hızlıdır, MPS zorlamaya gerek yok ama CLIP kesinlikle MPS olmalı.
    yolo = YOLO('yolov8n.pt') 
    encoder = SentenceTransformer('clip-ViT-B-32', device=device)
    
    # 3. Docker Veritabanına Bağlan
    try:
        client = QdrantClient(url="http://localhost:6333")
        # Basit bir bağlantı testi
        client.get_collections()
        print("Veritabanı bağlantısı BAŞARILI.")
    except Exception as e:
        print(f"HATA: Docker/Qdrant çalışmıyor olabilir! {e}")
        return

    # 4. Kamera Aç
    cap = cv2.VideoCapture(0)
    # Çözünürlüğü artırırsanız detay artar ama FPS düşebilir. M4 için 720p idealdir.
    cap.set(3, 1280)
    cap.set(4, 720)

    while True:
        ret, frame = cap.read()
        if not ret: break

        # A. YOLO ile Saati Bul
        results = yolo(frame, classes=[74], verbose=False) # 74: Clock

        for r in results:
            boxes = r.boxes
            for box in boxes:
                x1, y1, x2, y2 = map(int, box.xyxy[0])
                
                # Koordinat düzeltme (Negatif değerleri önle)
                h, w, _ = frame.shape
                x1, y1 = max(0, x1), max(0, y1)
                x2, y2 = min(w, x2), min(h, y2)

                # B. KESME (Crop) - Arka planı atıyoruz
                saat_crop = frame[y1:y2, x1:x2]
                if saat_crop.size == 0: continue
                
                # OpenCV -> PIL
                pil_img = Image.fromarray(cv2.cvtColor(saat_crop, cv2.COLOR_BGR2RGB))

                # C. VEKTÖR (Embedding)
                query_vector = encoder.encode(pil_img).tolist()

                # D. SORGULAMA (Search)
                hits = client.search(
                    collection_name=COLLECTION_NAME,
                    query_vector=query_vector,
                    limit=1
                )

                label = "Tanimlanamadi"
                color = (0, 0, 255) # Kırmızı

                if hits:
                    en_iyi = hits[0]
                    if en_iyi.score > BENZERLIK_SKORU:
                        marka = en_iyi.payload.get('marka_model', 'Bilinmiyor')
                        label = f"{marka} ({en_iyi.score:.2f})"
                        color = (0, 255, 0) # Yeşil

                # Çizim
                cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
                cv2.putText(frame, label, (x1, y1 - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)

        cv2.imshow("M4 Test Modu", frame)
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    main()