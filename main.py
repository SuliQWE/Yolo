import cv2
from datetime import datetime



cap = cv2.VideoCapture(0)

if not cap.isOpened():
    print("Камеры нету")

while True:
    ret , image = cap.read()
    if not ret:
        print('Кадра нету')
        exit()



    cv2.putText(image, 'Motion Web 19-ii group', (150, 30), cv2.FONT_HERSHEY_SIMPLEX,
                1, (0, 0, 200), 3)

    cv2.putText(image, datetime.now().strftime("%d.%m.%Y"), (450, 130), cv2.FONT_HERSHEY_SIMPLEX,
    1, (128, 128, 128), 2)

    cv2.putText(image, 'Sulaiman', (470, 450), cv2.FONT_HERSHEY_SIMPLEX,
                1, (128, 128, 128), 2)

    cv2.imshow('image',image)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()


