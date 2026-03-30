import cv2
from ultralytics import YOLO


TARGET_CLASS_NAME = "cell phone"


def run_phone_detection(camera_index: int = 0, conf_threshold: float = 0.35) -> None:
    """Run webcam phone detection using pretrained YOLOv8n."""
    # YOLO will auto-download this pretrained model on first run.
    model = YOLO("yolov8n.pt")

    cap = cv2.VideoCapture(camera_index)
    if not cap.isOpened():
        raise RuntimeError("Could not open webcam. Check camera permissions/device.")

    print("Starting phone detection. Press 'q' to quit.")

    while True:
        ret, frame = cap.read()
        if not ret:
            print("Failed to read frame from webcam.")
            break

        results = model(frame, verbose=False)
        phone_detected = False

        if results:
            result = results[0]
            names = result.names
            boxes = result.boxes

            if boxes is not None:
                for box in boxes:
                    cls_id = int(box.cls[0].item())
                    conf = float(box.conf[0].item())
                    class_name = names.get(cls_id, str(cls_id))

                    if class_name == TARGET_CLASS_NAME and conf >= conf_threshold:
                        phone_detected = True
                        x1, y1, x2, y2 = box.xyxy[0].int().tolist()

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
            cv2.putText(
                frame,
                "Mobile phone detected",
                (20, 40),
                cv2.FONT_HERSHEY_SIMPLEX,
                1.0,
                (0, 0, 255),
                2,
            )
            print("Mobile phone detected")
        else:
            cv2.putText(
                frame,
                "No phone detected",
                (20, 40),
                cv2.FONT_HERSHEY_SIMPLEX,
                1.0,
                (0, 255, 0),
                2,
            )

        cv2.imshow("Step 3 - Phone Detection", frame)

        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    run_phone_detection()
