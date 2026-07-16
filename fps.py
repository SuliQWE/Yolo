from ultralytics import YOLO
import cv2
import time

cap = cv2.VideoCapture(0)
model = YOLO('yolov8n.pt')

if not cap.isOpened():
    print("Cannot open video")
    exit()

prev_time = 0

while True:
    ret, image = cap.read()

    if not ret:
        print("Video ended")
        break

    current_time = time.time()
    fps = 1 / (current_time - prev_time)
    prev_time = current_time

    results = model(image, stream=True)

    people_count = 0

    for item in results:
        for k in item.boxes:

            x1, y1, x2, y2 = map(int, k.xyxy[0])

            conf = float(k.conf[0])
            cls = int(k.cls[0])

            label = model.names[cls]

            if conf < 0.5:
                continue

            if label == 'person':
                people_count += 1

            cv2.rectangle(image, (x1, y1), (x2, y2), (128, 90, 128), 2)

            cv2.putText(
                image,
                f'{label} {conf:.2f}',
                (x1, y1 - 10),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,   # ↓ уменьшил текст
                (255, 255, 255),
                1
            )

    cv2.putText(
        image,
        f'FPS: {int(fps)}',
        (20, 40),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.6,   # ↓ уменьшил
        (255, 255, 255),
        1
    )

    cv2.putText(
        image,
        f'People: {people_count}',
        (20, 80),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.6,   # ↓ уменьшил
        (255, 255, 255),
        1
    )

    cv2.imshow('image', image)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()