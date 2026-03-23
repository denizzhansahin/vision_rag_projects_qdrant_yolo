import cv2
from ultralytics import YOLO

VIDEO_PATH = "19847598-hd_1920_1080_60fps.mp4"

model = YOLO("yolov8s.pt")

cap = cv2.VideoCapture(VIDEO_PATH)

while True:
    ret, frame = cap.read()
    if not ret:
        break

    results = model(frame, conf=0.2)[0]

    print("Box sayısı:", len(results.boxes))

    annotated = results.plot()

    cv2.imshow("Test", annotated)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
