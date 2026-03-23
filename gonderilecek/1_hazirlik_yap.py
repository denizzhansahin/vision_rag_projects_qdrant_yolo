import os
import cv2
import numpy as np
from ultralytics import YOLO
from rembg import remove
from PIL import Image
from io import BytesIO

# --- AYARLAR ---
GIRIS_KLASORU = "nesne_resimleri"
CIKIS_KLASORU = "onay_bekleyenler"

ARKA_PLAN_SIL = True  # <<< BURADAN AÇ / KAPAT
# ----------------


def arka_plan_kaldir_bgr(bgr_img):
    """
    OpenCV BGR görüntüyü alır
    Arka planı siler
    Tekrar BGR formatında döner
    """
    rgb = cv2.cvtColor(bgr_img, cv2.COLOR_BGR2RGB)
    pil_img = Image.fromarray(rgb)

    img_bytes = BytesIO()
    pil_img.save(img_bytes, format="PNG")
    img_bytes = img_bytes.getvalue()

    output = remove(img_bytes)
    result = Image.open(BytesIO(output)).convert("RGBA")

    # Transparan arka planı siyah yap (embedding için daha stabil)
    bg = Image.new("RGB", result.size, (0, 0, 0))
    bg.paste(result, mask=result.split()[3])

    return cv2.cvtColor(np.array(bg), cv2.COLOR_RGB2BGR)


def main():
    print("--- ADIM 1: GÖRÜNTÜ İŞLEME VE KIRPMA ---")

    if ARKA_PLAN_SIL:
        print(">> Arka Plan Silme Modu AKTİF")
    else:
        print(">> Normal Crop Modu")

    model = YOLO('yolov8n.pt')

    if not os.path.exists(GIRIS_KLASORU):
        os.makedirs(GIRIS_KLASORU)
        print(f"Lütfen '{GIRIS_KLASORU}' klasörünü doldurun.")
        return

    for marka_model in os.listdir(GIRIS_KLASORU):
        input_path = os.path.join(GIRIS_KLASORU, marka_model)

        if os.path.isdir(input_path):

            output_path = os.path.join(CIKIS_KLASORU, marka_model)
            os.makedirs(output_path, exist_ok=True)

            print(f"> Klasör taranıyor: {marka_model}")

            sayac = 0

            for dosya in os.listdir(input_path):
                if dosya.lower().endswith(('.png', '.jpg', '.jpeg', '.webp')):
                    resim_yolu = os.path.join(input_path, dosya)

                    frame = cv2.imread(resim_yolu)
                    if frame is None:
                        continue

                    results = model(frame, classes=[74], verbose=False)

                    best_crop = None
                    max_area = 0

                    for r in results:
                        for box in r.boxes:
                            x1, y1, x2, y2 = map(int, box.xyxy[0])
                            alan = (x2 - x1) * (y2 - y1)

                            if alan > max_area:
                                max_area = alan

                                h, w, _ = frame.shape
                                x1, y1 = max(0, x1), max(0, y1)
                                x2, y2 = min(w, x2), min(h, y2)

                                best_crop = frame[y1:y2, x1:x2]

                    yeni_dosya_adi = f"{marka_model}_{sayac}.jpg"
                    kayit_yolu = os.path.join(output_path, yeni_dosya_adi)

                    if best_crop is not None:

                        # >>> OPSİYONEL ARKA PLAN SİLME
                        if ARKA_PLAN_SIL:
                            try:
                                best_crop = arka_plan_kaldir_bgr(best_crop)
                            except Exception as e:
                                print("Arka plan silme hatası:", e)

                        cv2.imwrite(kayit_yolu, best_crop)
                        print(f"  + Kaydedildi: {yeni_dosya_adi}")

                    else:
                        cv2.imwrite(kayit_yolu, frame)
                        print(f"  ! Saat bulunamadı, orijinal kaydedildi: {yeni_dosya_adi}")

                    sayac += 1

    print("\nBİTTİ! 'onay_bekleyenler' klasörünü kontrol edin.")


if __name__ == "__main__":
    main()
