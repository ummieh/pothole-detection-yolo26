from ultralytics import YOLO
import cv2
import cvzone

# ---- Settings: change these ----
MODEL = "n"                      # "s" for YOLO26s, "n" for YOLO26n
VIDEO_PATH = "pothole-video.mp4"
# --------------------------------

WEIGHTS = {
    "s": "weights/yolo26s_best.pt",
    "n": "weights/yolo26n_best.pt",
}

DISPLAY_WIDTH = 900
DISPLAY_HEIGHT = 506             # 16:9, so the video isn't stretched

cap = cv2.VideoCapture(VIDEO_PATH)
model = YOLO(WEIGHTS[MODEL])

while True:
    success, img = cap.read()
    if not success:
        break

    results = model(img, stream=True)
    for r in results:
        for box in r.boxes:
            x1, y1, x2, y2 = map(int, box.xyxy[0])
            w, h = x2 - x1, y2 - y1
            conf = int(box.conf[0] * 100)
            name = model.names[int(box.cls[0])]
            cvzone.cornerRect(img, (x1, y1, w, h))
            cvzone.putTextRect(img, f"{name} {conf}%", (x1, max(y1 - 10, 20)), scale=1)

    display_frame = cv2.resize(img, (DISPLAY_WIDTH, DISPLAY_HEIGHT))
    cv2.imshow(f"Pothole Detection (YOLO26{MODEL})", display_frame)

    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

cap.release()
cv2.destroyAllWindows()
