from tkinter import image_names

import cv2
from datetime import datetime
import os

save_dir = 'media'
os.makedirs(save_dir, exist_ok=True)

cap = cv2.VideoCapture(0)
face_model = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')

if not cap.isOpened():
    print('Камера не работает')
    exit()

counter = 0

while True:
    ret, image = cap.read()

    if not ret:
        print('Кадра Нету')
        break

    cv2.putText(image, 'Motion Web 19-ii group', (150, 30), cv2.FONT_HERSHEY_SIMPLEX,
                1, (0, 0, 200), 3, cv2.LINE_AA)

    cv2.putText(image, datetime.now().strftime("%d.%m.%Y"), (450, 130), cv2.FONT_HERSHEY_SIMPLEX,
                1, (128, 128, 128), 2,cv2.LINE_AA)

    cv2.putText(image, 'Sulaiman', (470, 450), cv2.FONT_HERSHEY_SIMPLEX,
                1, (128, 128, 128), 2,cv2.LINE_AA)

    cv2.imshow('image', image)

    noir = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

    test_face = face_model.detectMultiScale(noir, scaleFactor=1.1, minSize=(60, 60), minNeighbors=5)


    for (x,y,w,h) in test_face:
        cv2.rectangle(image,(x,y),(x+w,y+h),(0,255,0),2, cv2.LINE_AA)
        cv2.putText(image, 'Face', (x, y-10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0),2,cv2.LINE_AA)

    cv2.imshow('image',image)

    key = cv2.waitKey(1) & 0xFF
    if key == ord('s'):
        data_type = datetime.now().strftime('%Y%m%d_%H%M%S')
        image_name = f'{save_dir}/photo_{data_type}.jpg'
        cv2.imwrite(image_name, image)
        counter += 1
        print(f'Picture number {counter}')

        cv2.putText(image, 'Saved', (50,80), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0),2, cv2.LINE_AA)
        cv2.imshow('S for take photo',image)
        cv2.waitKey(300)

    elif key == ord('q'):
        break
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break


cap.release()
cv2.destroyAllWindows()
