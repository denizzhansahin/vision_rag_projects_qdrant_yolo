import cv2
import time
import torch
import numpy as np
from ultralytics import YOLO
import supervision as sv
from sentence_transformers import SentenceTransformer
from qdrant_client import QdrantClient
from PIL import Image
from scipy.spatial.distance import cosine

# --- AYARLAR ---
COLLECTION_NAME = "nesne_resimleri"
BENZERLIK_SKORU = 0.60
KAYIP_ZAMAN_ASIMI = 60 

class AkilliHafiza:
    def __init__(self, db_client, encoder):
        self.client = db_client
        self.encoder = encoder
        self.active_tracks = {}
        self.lost_tracks = []
        self.bilinmeyen_sayac = 0

    def kimlik_belirle(self, frame, track_id, bbox):
        x1, y1, x2, y2 = map(int, bbox)
        h, w, _ = frame.shape
        x1, y1, x2, y2 = max(0, x1), max(0, y1), min(w, x2), min(h, y2)
        crop = frame[y1:y2, x1:x2]
        
        if crop.size == 0: return "Hata", []

        pil_img = Image.fromarray(cv2.cvtColor(crop, cv2.COLOR_BGR2RGB))
        vector = self.encoder.encode(
            pil_img,
            normalize_embeddings=True
        ).tolist()

        simdiki_zaman = time.time()

        en_iyi_match_idx = -1
        en_kucuk_mesafe = 1.0 

        for i, lost in enumerate(self.lost_tracks):
            if (simdiki_zaman - lost['time']) > KAYIP_ZAMAN_ASIMI: continue
            dist = cosine(vector, lost['vector'])
            if dist < 0.20:
                if dist < en_kucuk_mesafe:
                    en_kucuk_mesafe = dist
                    en_iyi_match_idx = i
        
        if en_iyi_match_idx != -1:
            bulunan = self.lost_tracks.pop(en_iyi_match_idx)
            return bulunan['global_id'], vector

        result = self.client.query_points(
            collection_name=COLLECTION_NAME,
            query=vector,
            limit=1
        )

        hits = result.points

        if hits and hits[0].score > BENZERLIK_SKORU:
            return hits[0].payload.get('marka_model', 'Bilinmeyen_DB'), vector

                
        self.bilinmeyen_sayac += 1
        return f"Bilinmeyen_{self.bilinmeyen_sayac}", vector

def main():
    print("--- FULL TAKİP SİSTEMİ (M4 OPTİMİZE) ---")
    
    if torch.backends.mps.is_available():
        device = 'mps'
        print(">> DONANIM: Apple M4 GPU (MPS) Aktif 🚀")
    else:
        device = 'cpu'
        print(">> DONANIM: CPU Modu")
    
    yolo = YOLO('yolov8n.pt')
    encoder = SentenceTransformer('clip-ViT-B-32', device=device)
    
    try:
        client = QdrantClient(url="http://localhost:6333")
    except:
        print("HATA: Docker/Qdrant çalışmıyor! 'docker ps' ile kontrol edin.")
        return

    tracker = sv.ByteTrack() 
    hafiza = AkilliHafiza(client, encoder)
    
    box_annotator = sv.BoxAnnotator()
    label_annotator = sv.LabelAnnotator()

    cap = cv2.VideoCapture(0)
    cap.set(3, 1280)
    cap.set(4, 720)

    print("Kamera başlatıldı. Çıkış için 'q' basın.")

    while True:
        ret, frame = cap.read()
        if not ret: break

        # --- DÜZELTME BURADA YAPILDI ---
        # classes parametresi kaldırıldı, artık her nesneyi görür.
        results = yolo(frame, verbose=False)[0]
        
        detections = sv.Detections.from_ultralytics(results)
        detections = tracker.update_with_detections(detections)

        current_ids = []
        if detections.tracker_id is not None:
             current_ids = list(detections.tracker_id)

        labels = []
        
        for i, track_id in enumerate(current_ids):
            bbox = detections.xyxy[i]
            
            if track_id not in hafiza.active_tracks:
                kimlik, vector = hafiza.kimlik_belirle(frame, track_id, bbox)
                hafiza.active_tracks[track_id] = {
                    'global_id': kimlik,
                    'vector': vector, 
                    'last_seen': time.time()
                }
            else:
                hafiza.active_tracks[track_id]['last_seen'] = time.time()
            
            global_name = hafiza.active_tracks[track_id]['global_id']
            labels.append(f"#{track_id} {global_name}")

        keys_to_remove = []
        for t_id, data in hafiza.active_tracks.items():
            if t_id not in current_ids:
                hafiza.lost_tracks.append({
                    'global_id': data['global_id'],
                    'vector': data['vector'],
                    'time': time.time()
                })
                keys_to_remove.append(t_id)
        
        for k in keys_to_remove:
            del hafiza.active_tracks[k]

        annotated_frame = box_annotator.annotate(scene=frame.copy(), detections=detections)
        annotated_frame = label_annotator.annotate(
            scene=annotated_frame, detections=detections, labels=labels
        )
        
        cv2.putText(annotated_frame, f"Aktif: {len(hafiza.active_tracks)}", (20, 40), 
                    cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)

        cv2.imshow("M4 Akilli Takip", annotated_frame)
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    main()