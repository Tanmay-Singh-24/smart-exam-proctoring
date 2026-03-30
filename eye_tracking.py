import cv2
import mediapipe as mp
import numpy as np
import subprocess
from pathlib import Path
from urllib.request import urlretrieve


# Landmark indices for eyes/iris in MediaPipe Face Mesh.
LEFT_EYE_CORNERS = (33, 133)
RIGHT_EYE_CORNERS = (362, 263)
LEFT_IRIS = [474, 475, 476, 477]
RIGHT_IRIS = [469, 470, 471, 472]

MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/face_landmarker/"
    "face_landmarker/float16/latest/face_landmarker.task"
)
MODEL_PATH = Path(__file__).parent / "models" / "face_landmarker.task"


def _to_pixel(landmark, frame_width: int, frame_height: int) -> tuple[int, int]:
    """Convert normalized landmark coordinates to pixel coordinates."""
    x = int(landmark.x * frame_width)
    y = int(landmark.y * frame_height)
    return x, y


def _iris_horizontal_ratio(landmarks, iris_ids, corner_ids, w: int, h: int) -> float:
    """Return iris center x-position normalized inside eye corner span (0..1)."""
    iris_points = np.array([_to_pixel(landmarks[i], w, h) for i in iris_ids], dtype=np.float32)
    iris_center_x = float(np.mean(iris_points[:, 0]))

    corner_a_x, _ = _to_pixel(landmarks[corner_ids[0]], w, h)
    corner_b_x, _ = _to_pixel(landmarks[corner_ids[1]], w, h)

    left_x = float(min(corner_a_x, corner_b_x))
    right_x = float(max(corner_a_x, corner_b_x))
    width = max(right_x - left_x, 1.0)

    return (iris_center_x - left_x) / width


def _get_face_mesh_backend():
    """Return a backend config for either Solutions API or Tasks API."""
    try:
        return {"type": "solutions", "module": mp.solutions.face_mesh}
    except AttributeError:
        from mediapipe.tasks import python as mp_python
        from mediapipe.tasks.python import vision

        MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
        if not MODEL_PATH.exists():
            print("Downloading pretrained face landmark model (one-time setup)...")
            try:
                urlretrieve(MODEL_URL, MODEL_PATH)
            except Exception as exc:
                # macOS Python installs can fail cert validation in urllib; curl often works.
                curl_cmd = ["curl", "-L", "--fail", "-o", str(MODEL_PATH), MODEL_URL]
                curl_result = subprocess.run(curl_cmd, capture_output=True, text=True)
                if curl_result.returncode != 0:
                    raise RuntimeError(
                        "Failed to download face_landmarker.task model. "
                        f"Download it manually from {MODEL_URL} to {MODEL_PATH}"
                    ) from exc

        base_options = mp_python.BaseOptions(model_asset_path=str(MODEL_PATH))
        options = vision.FaceLandmarkerOptions(
            base_options=base_options,
            num_faces=1,
            output_face_blendshapes=False,
            output_facial_transformation_matrixes=False,
        )
        landmarker = vision.FaceLandmarker.create_from_options(options)

        return {"type": "tasks", "landmarker": landmarker}


def run_eye_tracking(camera_index: int = 0) -> None:
    """Run webcam-based eye tracking and basic attention detection."""
    cap = cv2.VideoCapture(camera_index)
    if not cap.isOpened():
        raise RuntimeError("Could not open webcam. Check camera permissions/device.")

    backend = _get_face_mesh_backend()

    print("Starting eye tracking. Press 'q' to quit.")

    if backend["type"] == "solutions":
        face_mesh_module = backend["module"]
        context = face_mesh_module.FaceMesh(
            max_num_faces=1,
            refine_landmarks=True,
            min_detection_confidence=0.5,
            min_tracking_confidence=0.5,
        )
    else:
        context = None

    with context if context is not None else _NullContext():
        while True:
            ret, frame = cap.read()
            if not ret:
                print("Failed to read frame from webcam.")
                break

            frame = cv2.flip(frame, 1)
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

            if backend["type"] == "solutions":
                result = context.process(rgb)
                has_face = bool(result.multi_face_landmarks)
                face_landmarks = (
                    result.multi_face_landmarks[0].landmark if has_face else None
                )
            else:
                mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
                detection = backend["landmarker"].detect(mp_image)
                has_face = bool(detection.face_landmarks)
                face_landmarks = detection.face_landmarks[0] if has_face else None

            h, w = frame.shape[:2]
            status_text = "Attentive"
            status_color = (0, 255, 0)

            if has_face:

                left_ratio = _iris_horizontal_ratio(
                    face_landmarks, LEFT_IRIS, LEFT_EYE_CORNERS, w, h
                )
                right_ratio = _iris_horizontal_ratio(
                    face_landmarks, RIGHT_IRIS, RIGHT_EYE_CORNERS, w, h
                )
                gaze_ratio = (left_ratio + right_ratio) / 2.0

                # Simple threshold: extreme left/right gaze suggests looking away.
                if gaze_ratio < 0.30 or gaze_ratio > 0.70:
                    status_text = "Looking Away"
                    status_color = (0, 0, 255)

                # Draw iris centers for visual feedback.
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
            else:
                status_text = "Face not found"
                status_color = (0, 0, 255)

            cv2.putText(
                frame,
                status_text,
                (20, 40),
                cv2.FONT_HERSHEY_SIMPLEX,
                1.0,
                status_color,
                2,
            )

            if status_text == "Looking Away":
                print("Looking Away")

            cv2.imshow("Step 2 - Eye Tracking", frame)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break

    if backend["type"] == "tasks":
        backend["landmarker"].close()

    cap.release()
    cv2.destroyAllWindows()


class _NullContext:
    """Small context manager used when backend does not need `with` setup."""

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb):
        return False


if __name__ == "__main__":
    run_eye_tracking()
