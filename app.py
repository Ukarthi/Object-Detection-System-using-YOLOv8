from ultralytics import YOLO
import cv2
import cvzone

# Load YOLO model
model = YOLO("yolov8n.pt")

# Start webcam
cap = cv2.VideoCapture(0)

while True:

    success, img = cap.read()

    results = model(img, stream=True)

    for r in results:

        boxes = r.boxes

        for box in boxes:

            x1, y1, x2, y2 = box.xyxy[0]

            x1, y1, x2, y2 = int(x1), int(y1), int(x2), int(y2)

            confidence = round(float(box.conf[0]), 2)

            cls = int(box.cls[0])

            cv2.rectangle(
                img,
                (x1, y1),
                (x2, y2),
                (255, 0, 255),
                2
            )

            cvzone.putTextRect(
                img,
                f"{model.names[cls]} {confidence}",
                (x1, y1)
            )

    cv2.imshow("Object Detection", img)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()