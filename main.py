import time

import cv2
import mediapipe as mp
import numpy as np
from ultralytics import YOLO

from eye_tracking import (
    LEFT_EYE_CORNERS,
    LEFT_IRIS,
    RIGHT_EYE_CORNERS,
    RIGHT_IRIS,
    _get_face_mesh_backend,
    _iris_horizontal_ratio,
    _to_pixel,
)
from logger import ViolationLogger
from phone_detection import TARGET_CLASS_NAME


def run_smart_proctoring(camera_index: int = 0) -> None:
    """Run integrated exam proctoring with one webcam feed."""
    face_cascade = cv2.CascadeClassifier(
        cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
    )
    if face_cascade.empty():
        raise RuntimeError("Failed to load Haar cascade model.")

    gaze_backend = _get_face_mesh_backend()
    yolo_model = YOLO("yolov8n.pt")
    logger = ViolationLogger("violations.log")

    cap = cv2.VideoCapture(camera_index)
    if not cap.isOpened():
        raise RuntimeError("Could not open webcam. Check camera permissions/device.")

    if gaze_backend["type"] == "solutions":
        face_mesh_module = gaze_backend["module"]
        face_mesh_ctx = face_mesh_module.FaceMesh(
            max_num_faces=1,
            refine_landmarks=True,
            min_detection_confidence=0.5,
            min_tracking_confidence=0.5,
        )
    else:
        face_mesh_ctx = None

    last_logged_at: dict[str, float] = {}
    log_cooldown_sec = 5.0
    prev_time = time.time()

    # Run YOLO every Nth frame to keep real-time FPS stable on laptops.
    yolo_every_n_frames = 3
    frame_idx = 0
    cached_phone_boxes: list[tuple[int, int, int, int, float]] = []

    print("Starting Smart Exam Proctoring. Press 'q' to quit.")

    while True:
        ret, frame = cap.read()
        if not ret:
            print("Failed to read frame from webcam.")
            break

        frame_idx += 1
        frame = cv2.flip(frame, 1)
        h, w = frame.shape[:2]
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

        alerts: list[str] = []

        # 1) Face detection
        faces = face_cascade.detectMultiScale(
            gray,
            scaleFactor=1.2,
            minNeighbors=5,
            minSize=(60, 60),
        )
        face_count = len(faces)

        for (x, y, fw, fh) in faces:
            cv2.rectangle(frame, (x, y), (x + fw, y + fh), (0, 255, 0), 2)

        if face_count == 0:
            alerts.append("No face detected")
        elif face_count > 1:
            alerts.append("Multiple people detected")

        # 2) Eye tracking (looking away)
        has_face_landmarks = False
        face_landmarks = None

        if gaze_backend["type"] == "solutions":
            result = face_mesh_ctx.process(rgb)
            if result.multi_face_landmarks:
                has_face_landmarks = True
                face_landmarks = result.multi_face_landmarks[0].landmark
        else:
            mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
            detection = gaze_backend["landmarker"].detect(mp_image)
            if detection.face_landmarks:
                has_face_landmarks = True
                face_landmarks = detection.face_landmarks[0]

        if has_face_landmarks and face_landmarks is not None:
            left_ratio = _iris_horizontal_ratio(
                face_landmarks, LEFT_IRIS, LEFT_EYE_CORNERS, w, h
            )
            right_ratio = _iris_horizontal_ratio(
                face_landmarks, RIGHT_IRIS, RIGHT_EYE_CORNERS, w, h
            )
            gaze_ratio = (left_ratio + right_ratio) / 2.0

            if gaze_ratio < 0.30 or gaze_ratio > 0.70:
                alerts.append("Looking Away")

            for iris_ids in (LEFT_IRIS, RIGHT_IRIS):
                iris_points = np.array(
                    [_to_pixel(face_landmarks[i], w, h) for i in iris_ids], dtype=np.int32
                )
                center = tuple(np.mean(iris_points, axis=0).astype(int))
                cv2.circle(frame, center, 3, (255, 255, 0), -1)

            cv2.putText(
                frame,
                f"Gaze Ratio: {gaze_ratio:.2f}",
                (20, 80),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (255, 255, 0),
                2,
            )

        # 3) Phone detection
        if frame_idx % yolo_every_n_frames == 0:
            cached_phone_boxes = []
            yolo_results = yolo_model(frame, verbose=False)
            if yolo_results:
                boxes = yolo_results[0].boxes
                names = yolo_results[0].names

                if boxes is not None:
                    for box in boxes:
                        cls_id = int(box.cls[0].item())
                        conf = float(box.conf[0].item())
                        class_name = names.get(cls_id, str(cls_id))
                        if class_name == TARGET_CLASS_NAME and conf >= 0.35:
                            x1, y1, x2, y2 = box.xyxy[0].int().tolist()
                            cached_phone_boxes.append((x1, y1, x2, y2, conf))

        phone_detected = len(cached_phone_boxes) > 0
        for x1, y1, x2, y2, conf in cached_phone_boxes:
            cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 0, 255), 2)
            cv2.putText(
                frame,
                f"{TARGET_CLASS_NAME}: {conf:.2f}",
                (x1, max(20, y1 - 10)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (0, 0, 255),
                2,
            )

        if phone_detected:
            alerts.append("Mobile phone detected")

        # 4) Render summary and log violations with cooldown
        cv2.rectangle(frame, (10, 10), (430, 190), (25, 25, 25), -1)
        cv2.putText(
            frame,
            f"Faces: {face_count}",
            (20, 40),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (255, 255, 0),
            2,
        )

        if alerts:
            for i, text in enumerate(alerts):
                y = 75 + (i * 35)
                cv2.putText(
                    frame,
                    text,
                    (20, y),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.9,
                    (0, 0, 255),
                    2,
                )

                now = time.time()
                last_time = last_logged_at.get(text, 0.0)
                if now - last_time >= log_cooldown_sec:
                    logger.log_event(text)
                    last_logged_at[text] = now
        else:
            cv2.putText(
                frame,
                "Status: Normal",
                (20, 75),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.9,
                (0, 255, 0),
                2,
            )

        now_time = time.time()
        fps = 1.0 / max(now_time - prev_time, 1e-6)
        prev_time = now_time
        cv2.putText(
            frame,
            f"FPS: {fps:.1f}",
            (20, h - 20),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (255, 255, 255),
            2,
        )

        cv2.imshow("AI-Based Smart Exam Proctoring System", frame)
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

    if face_mesh_ctx is not None:
        face_mesh_ctx.close()
    if gaze_backend["type"] == "tasks":
        gaze_backend["landmarker"].close()

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    run_smart_proctoring()
