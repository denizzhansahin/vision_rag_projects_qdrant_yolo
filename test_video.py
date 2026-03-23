import cv2
import time
import torch
import numpy as np
from ultralytics import YOLO
import supervision as sv
from sentence_transformers import SentenceTransformer
from qdrant_client import QdrantClient
from qdrant_client.models import VectorParams, Distance
from PIL import Image
from scipy.spatial.distance import cosine

# ---------------- AYARLAR ----------------
VIDEO_PATH = "19847598-hd_1920_1080_60fps.mp4"
OUTPUT_PATH = "cikti.mp4"

VIDEO_KAYDET = True  # <<< BURADAN AÇ / KAPAT

COLLECTION_NAME = "nesne_resimleri"
BENZERLIK_SKORU = 0.60
KAYIP_ZAMAN_ASIMI = 60
FRAME_SKIP = 1
# ----------------------------------------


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

        if crop.size == 0:
            return "Hata", []

        pil_img = Image.fromarray(cv2.cvtColor(crop, cv2.COLOR_BGR2RGB))

        vector = self.encoder.encode(
            pil_img,
            normalize_embeddings=True
        ).tolist()

        simdiki_zaman = time.time()

        # Önce kayıp tracklerde ara
        en_iyi_match_idx = -1
        en_kucuk_mesafe = 1.0

        for i, lost in enumerate(self.lost_tracks):
            if (simdiki_zaman - lost['time']) > KAYIP_ZAMAN_ASIMI:
                continue

            dist = cosine(vector, lost['vector'])
            if dist < 0.20 and dist < en_kucuk_mesafe:
                en_kucuk_mesafe = dist
                en_iyi_match_idx = i

        if en_iyi_match_idx != -1:
            bulunan = self.lost_tracks.pop(en_iyi_match_idx)
            return bulunan['global_id'], vector

        # Qdrant sorgu
        result = self.client.query_points(
            collection_name=COLLECTION_NAME,
            query=vector,
            limit=1
        )

        hits = result.points

        if hits and hits[0].score > BENZERLIK_SKORU:
            return hits[0].payload.get("marka_model", "DB_Kayitli"), vector

        self.bilinmeyen_sayac += 1
        return f"Bilinmeyen_{self.bilinmeyen_sayac}", vector


def main():
    print("🎬 VIDEO AKILLI TAKİP SİSTEMİ")

    # Donanım kontrol
    if torch.backends.mps.is_available():
        device = 'mps'
        print(">> Apple M4 GPU (MPS) Aktif 🚀")
    else:
        device = 'cpu'
        print(">> CPU Modu")

    yolo = YOLO("yolov8s.pt")
    encoder = SentenceTransformer("clip-ViT-B-32", device=device)

    try:
        client = QdrantClient(url="http://localhost:6333")
    except:
        print("❌ Qdrant çalışmıyor!")
        return

    collections = [c.name for c in client.get_collections().collections]

    if COLLECTION_NAME not in collections:
        print("📦 Koleksiyon oluşturuluyor...")
        client.create_collection(
            collection_name=COLLECTION_NAME,
            vectors_config=VectorParams(
                size=512,
                distance=Distance.COSINE
            )
        )

    tracker = sv.ByteTrack()
    hafiza = AkilliHafiza(client, encoder)

    box_annotator = sv.BoxAnnotator()
    label_annotator = sv.LabelAnnotator()

    cap = cv2.VideoCapture(VIDEO_PATH)

    if not cap.isOpened():
        print("❌ Video açılamadı!")
        return

    fps = cap.get(cv2.CAP_PROP_FPS)
    width = int(cap.get(3))
    height = int(cap.get(4))
    delay = int(1000 / fps) if fps > 0 else 30

    # >>> OPSİYONEL VIDEO WRITER
    out = None
    if VIDEO_KAYDET:
        fourcc = cv2.VideoWriter_fourcc(*'mp4v')
        out = cv2.VideoWriter(OUTPUT_PATH, fourcc, fps, (width, height))
        print("💾 Video kaydı aktif")
    else:
        print("🖥️ Sadece ekranda gösterim")

    frame_count = 0

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        frame_count += 1
        if frame_count % FRAME_SKIP != 0:
            continue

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

            labels.append(f"#{track_id} {hafiza.active_tracks[track_id]['global_id']}")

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

        annotated_frame = box_annotator.annotate(frame.copy(), detections)
        annotated_frame = label_annotator.annotate(annotated_frame, detections, labels)

        cv2.putText(
            annotated_frame,
            f"Aktif: {len(hafiza.active_tracks)}",
            (20, 40),
            cv2.FONT_HERSHEY_SIMPLEX,
            1,
            (0, 255, 0),
            2
        )

        # >>> SADECE TRUE İSE KAYDET
        if VIDEO_KAYDET and out is not None:
            out.write(annotated_frame)

        cv2.imshow("Akilli Takip Video", annotated_frame)

        if cv2.waitKey(delay) & 0xFF == ord('q'):
            break

    cap.release()

    if VIDEO_KAYDET and out is not None:
        out.release()

    cv2.destroyAllWindows()

    print("✅ İşlem tamamlandı.")
    if VIDEO_KAYDET:
        print("📁 Çıktı:", OUTPUT_PATH)


if __name__ == "__main__":
    main()
