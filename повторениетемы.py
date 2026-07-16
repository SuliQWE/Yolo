import cv2
from ultralytics import YOLO
from datetime import datetime
import os
from ultralytics import YOLO

model = YOLO('yolov8n.pt')
name_classes = ['airplane', 'cat', 'dog', 'car']




screen_dir = 'screenshots'
os.makedirs(screen_dir, exist_ok=True)
video_dir = 'videos'
os.makedirs(video_dir, exist_ok=True)
video_count = len(os.listdir(video_dir))
save_count = len(os.listdir(screen_dir))



cap = cv2.VideoCapture('photo_2026-05-21_18-20-22.jpg')

frame_width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
print(frame_width)
frame_height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
print(frame_height)
image_fps = cap.get(cv2.CAP_PROP_FPS)
print(image_fps)

if image_fps == 0:
    image_fps = 30

name_time = datetime.now().strftime('%d_%m_%Y')
rec = cv2.VideoWriter_fourcc(*'mp4v')

if not cap.isOpened():
    print("Cannot open camera")
    exit()

while True:
    ret, frame = cap.read()
    if not ret:
        print('No ret')
        break
    resized = cv2.resize(frame, (640, 480))

    date = datetime.now().strftime('%d.%m.%Y %H:%M:%S')

    cv2.putText(resized, 'Motion Web 19-ii group', (150, 30), cv2.FONT_HERSHEY_SIMPLEX,
                1, (0, 0, 200), 3, cv2.LINE_AA)

    cv2.putText(resized, date, (300, 130), cv2.FONT_HERSHEY_SIMPLEX,
                1, (128, 128, 128), 2, cv2.LINE_AA)

    cv2.putText(resized, 'Sulaiman', (470, 450), cv2.FONT_HERSHEY_SIMPLEX,
                1, (128, 128, 128), 2, cv2.LINE_AA)

    result = model(resized, stream=True)

    for i in result:
        for n in i.boxes:
            conf = round(float(n.conf[0]), 2)
            cls = int(n.cls[0])
            label = model.names[cls]

            if label not in name_classes:
                continue

            x , y , w , h = map(int, n.xyxy[0])
            cv2.rectangle(resized, (x, y), (w, h), (128, 90, 128), 2)
            cv2.putText(resized, f'{label}{int(conf * 100)}%', (x, y - 25), cv2.FONT_HERSHEY_SIMPLEX, 1, (30, 0, 255), 3)

    cv2.imshow('frame',resized)


    key = cv2.waitKey(0) & 0xFF

    if key == ord('q'):
        break
    elif key == ord('v'):
        video_count += 1
        out = cv2.VideoWriter(f'{video_dir}/video_{video_count}_date_{name_time}.mp4', rec, image_fps, (640, 480))
        out.write(resized)
    elif key == ord('s'):
        save_count += 1
        file_name = f'{screen_dir}/screenshot_{save_count}_date_{name_time}.jpg'
        cv2.imwrite(file_name, resized)
        cv2.imshow(file_name,resized)




cap.release()
cv2.destroyAllWindows()