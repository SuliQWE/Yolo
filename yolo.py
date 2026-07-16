from ultralytics import YOLO
import cv2


cap = cv2.VideoCapture('test1.mp4')
model = YOLO('yolov8n.pt')


if not cap.isOpened():
    print("Cannot open camera")
    exit()


while True:
    ret, image = cap.read()
    if not ret:
        print("Video ended")
        break

    result = model(image, stream=True)

    for item in result:
        for k in item.boxes:
            x , y , w, h = map(int, k.xyxy[0])
            conf = float(k.conf[0])
            cls = int(k.cls[0])
            label = model.names[cls]

            if conf < 0.5:
                continue
            cv2.rectangle(image, (x, y), (w, h), (128, 90, 128), 1)
            cv2.putText(image, f'{label}{conf:.2f}',(x, y-25), cv2.FONT_ITALIC  , 1, (255, 255, 255), 1)

    cv2.imshow('image', image)


    if cv2.waitKey(1) & 0xFF == ord('q'):
        break
cap.release()
cv2.destroyAllWindows()