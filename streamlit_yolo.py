from ultralytics import YOLO
import streamlit as st
import cv2
import time


st.sidebar.title("Настройки")

model_name = st.sidebar.selectbox(
    "Выбери модель",
    [
        "yolov8n.pt",
        "yolo11n.pt",
        "yolo26n.pt"
    ]
)

confidence = st.sidebar.slider(
    "Точность",
    min_value=0.1,
    max_value=1.0,
    value=0.5,
    step=0.05
)


run = st.sidebar.button("Запустить")


st.title(
    'OpenCV + YOLO + Streamlit'
)


model = YOLO(model_name)


frame_window = st.image([])



if run:

    cap = cv2.VideoCapture(0)

    if not cap.isOpened():
        st.error("Камера не открылась")
        st.stop()

    prev_time = 0

    while run:

        ret, image = cap.read()

        if not ret:
            st.error("Ошибка камеры")
            break

        current_time = time.time()

        fps = 1 / (current_time - prev_time)
        prev_time = current_time


        results = model(image, stream=True)

        people_count = 0

        for item in results:

            for box in item.boxes:

                x1, y1, x2, y2 = map(int, box.xyxy[0])

                conf = float(box.conf[0])

                cls = int(box.cls[0])

                label = model.names[cls]

                if conf < confidence:
                    continue

                if label == "person":
                    people_count += 1

                cv2.rectangle(
                    image,
                    (x1, y1),
                    (x2, y2),
                    (128, 90, 128),
                    1
                )

                cv2.putText(
                    image,
                    f"{label} {int(conf * 100)}%",
                    (x1, y1 - 10),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.5,
                    (255, 255, 255),
                    1,
                    cv2.LINE_AA
                )

        cv2.putText(
            image,
            f"FPS: {int(fps)}",
            (20, 40),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (255, 255, 255),
            1,
            cv2.LINE_AA
        )

        cv2.putText(
            image,
            f"People: {people_count}",
            (20, 80),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (255, 255, 255),
            1,
            cv2.LINE_AA
        )

        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

        frame_window.image(image)

    cap.release()

else:
    st.info("Нажми 'Запустить'")