import cv2
import os


cap = cv2.VideoCapture(0)
save_dir = 'motion_media'
motion_dir = f'{save_dir}/motion'
threshold_dir = f'{save_dir}/threshold'
os.makedirs(save_dir, exist_ok=True)
os.makedirs(motion_dir, exist_ok=True)
os.makedirs(threshold_dir, exist_ok=True)

if not cap.isOpened():
    print('No camera found')
    exit()

print('Motion Detect activated')
print('[s] take photo')
print('[q] exit')
print('[r] reset background')

ret, image1 = cap.read()
ret, image2 = cap.read()

sensitivity = 50
min_area = 500
save_count = 1



while True:
    diff = cv2.absdiff(image1, image2)

    gray = cv2.cvtColor(diff, cv2.COLOR_BGR2GRAY)

    blur = cv2.GaussianBlur(gray, (5,5), 0)

    _, thresh = cv2.threshold(blur, sensitivity, 255, cv2.THRESH_BINARY)

    dilated = cv2.dilate(thresh, None, iterations=3)

    contours , _ = cv2.findContours(dilated, cv2.RETR_TREE, cv2.CHAIN_APPROX_SIMPLE)

    display_frame = image1.copy()

    motion_detected = False

    for contour in contours:
        area = cv2.contourArea(contour)

        if area < min_area:
            continue

        motion_detected = True

        x, y, w, h = cv2.boundingRect(contour)

        cv2.rectangle(display_frame, (x, y), (x + w, y + h), (255, 0, 0), 2)

        cv2.putText(display_frame, f'Area: {int(area)}', (x , y - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1 )

    status = 'Motion Detected' if motion_detected else ' Motion no Detected'
    color = (0, 0, 255) if motion_detected else (0, 255, 0)

    cv2.putText(display_frame, status, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)

    cv2.putText(display_frame, f'Sensitivity: {sensitivity}', (10, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 220, 180), 2)
    cv2.imshow('image', display_frame)
    cv2.imshow('Threshold', thresh)

    key = cv2.waitKey(1) & 0xFF


    if key == ord('q'):
        print('Exit')
        break
    elif key == ord('s'):
        # filename = f'{save_dir}/motion_detected_{cv2.getTickCount()}.png'
        filename = f'{motion_dir}/motion_detected_{save_count}.png'
        filename2 = f'{threshold_dir}/threshold_{save_count}.png'
        cv2.imwrite(filename, display_frame)
        cv2.imwrite(filename2, thresh)
        print(f'Saved: {filename}')
        print(f'Saved: {filename2}')
        save_count += 1
    elif key == ord('r'):
        print('Reset')
        ret, image1 = cap.read()
        ret, image2 = cap.read()
        continue
    elif key == ord('+') or key == ord('='):
        sensitivity = min(sensitivity + 5, 100)
        print(f'Sensitivity: {sensitivity}')
    elif key == ord('-'):
        sensitivity = max(sensitivity - 5, 5)
        print(f'Sensitivity: {sensitivity}')

    image1 = image2
    ret, image2 = cap.read()

    if not ret:
        print('No camera found')
        break

cap.release()
cv2.destroyAllWindows()