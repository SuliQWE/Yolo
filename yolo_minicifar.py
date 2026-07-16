from ultralytics import YOLO
import cv2
import time
import os
from datetime import datetime

save_dir = 'yolocifar_media'
video_dir = f'{save_dir}/video'
screenshot_dir = f'{save_dir}/screenshot'
os.makedirs(save_dir, exist_ok=True)
os.makedirs(video_dir, exist_ok=True)
os.makedirs(screenshot_dir, exist_ok=True)
video_count = len(os.listdir(video_dir))

cap = cv2.VideoCapture('dog_video1.mp4')

frame_width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
print(frame_width)
frame_height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
print(frame_height)
image_fps = cap.get(cv2.CAP_PROP_FPS)
print(image_fps)

if image_fps == 0:
    image_fps = 30

rec = cv2.VideoWriter_fourcc(*'mp4v')
video_count += 1
out = cv2.VideoWriter(f'{video_dir}/video_{video_count}.mp4', rec, image_fps, (frame_width, frame_height))



model = YOLO('yolov8n.pt')

if not cap.isOpened():
    print("Cannot open camera")
    exit()

print('Yolo Cifar start')
print('[s] take photo')
print('[q] exit')


prev = 0
save_count = len(os.listdir(screenshot_dir))
while True:
    ret, image = cap.read()
    if not ret:
        print("Cannot read from camera")
        break
    date = datetime.strftime(datetime.now(), '%Y%m%d-%H%M%S')
    cv2.putText(image,f'Date:{date}',(20,120),cv2.FONT_HERSHEY_SIMPLEX, 1, (0,0,255), 3 )
    cv2.putText(image, 'Motion Web 19-ii group', (150, 60), cv2.FONT_HERSHEY_SIMPLEX,
                1, (0, 0, 200), 3)
    cv2.putText(image, 'Sulaiman', (470, 450), cv2.FONT_HERSHEY_SIMPLEX,
                1, (128, 128, 128), 3)

    current = time.time()
    fps = 1/(current - prev)
    prev = current

    people_count = 0


    result = model(image, stream=True)

    for i in result:
        for k in i.boxes:
            x,y,w,h = map(int, k.xyxy[0])
            conf = float(k.conf[0])
            cls = int(k.cls[0])

            label = model.names[cls]

            if conf < 0.5:
                continue

            if label == 'person':
                people_count += 1
            cv2.rectangle(image, (x,y),(w,h), (150,30,150), 3)
            cv2.putText(image, f'{label}{int(conf * 100)}%', (x, y-25),cv2.FONT_HERSHEY_SIMPLEX,1, (30,0,255), 3)
    cv2.putText(image, f'FPS:{int(fps)}', (20,40), cv2.FONT_HERSHEY_SIMPLEX,1, (255,0,255), 3)
    cv2.putText(image, f'People:{people_count}', (20,80), cv2.FONT_HERSHEY_SIMPLEX,1, (255,0,255), 3)
    cv2.imshow("Image", image)
    out.write(image)

    key = cv2.waitKey(1) & 0xFF

    if key == ord('q'):
        break
    elif key == ord('s'):
        save_count += 1
        screen = f'{screenshot_dir}/threshold_{save_count}.png'
        cv2.imwrite(screen, image)
        print(f'Saved: {screen}')


cap.release()
out.release()
cv2.destroyAllWindows()





