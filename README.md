# AI-Based Smart Exam Proctoring System

A real-time computer vision project for webcam-based exam monitoring. The system combines face detection, eye-gaze tracking, and mobile phone detection, then logs suspicious events with timestamps.

## Features

- Face detection using OpenCV Haar Cascades
- Eye tracking and basic attention estimation using MediaPipe Face Mesh landmarks
- Mobile phone detection using YOLOv8 (`yolov8n.pt`)
- Unified proctoring pipeline in `main.py`
- Violation logging to `violations.log` with cooldown handling
- Real-time visualization with on-screen alerts and FPS

## Project Structure

```text
CV/
├── main.py                 # Integrated proctoring pipeline
├── face_detection.py       # Standalone face detection module
├── eye_tracking.py         # Standalone eye tracking module
├── phone_detection.py      # Standalone phone detection module
├── logger.py               # Violation logger utility
├── requirements.txt        # Python dependencies
├── yolov8n.pt              # YOLO model weights
├── models/
│   └── face_landmarker.task
└── violations.log          # Runtime event log (generated/updated)
```

## How It Works

`main.py` processes webcam frames in a loop and performs:

1. Face count checks (`No face detected`, `Multiple people detected`)
2. Eye-gaze ratio estimation (`Looking Away` when ratio is outside threshold)
3. Phone detection (`Mobile phone detected`)
4. Violation logging with a cooldown (default: 5 seconds per alert type)

## Requirements

- Python 3.10+
- macOS/Linux/Windows with webcam access
- Installed dependencies from `requirements.txt`

Dependencies:

- `opencv-python==4.13.0.92`
- `mediapipe==0.10.33`
- `numpy==2.4.3`
- `ultralytics==8.4.27`

## Installation

```bash
# 1) Create and activate virtual environment
python3 -m venv .venv
source .venv/bin/activate

# 2) Install dependencies
pip install -r requirements.txt
```

## Run the Integrated Proctoring App

```bash
python main.py
```

Press `q` to quit the camera window.

## Run Individual Modules

```bash
python face_detection.py
python eye_tracking.py
python phone_detection.py
```

## Output and Logging

- Live window title: `AI-Based Smart Exam Proctoring System`
- Violation logs are appended to `violations.log` in this format:

```text
[HH:MM:SS] Looking Away
[HH:MM:SS] Mobile phone detected
```

## Notes

- If MediaPipe Solutions API is unavailable in your environment, the eye-tracking module falls back to MediaPipe Tasks API and uses `models/face_landmarker.task`.
- YOLO inference in `main.py` runs every 3rd frame to improve real-time performance on laptops.
- Ensure camera permissions are granted to your terminal/IDE.

## Future Improvements

- Add configurable thresholds via CLI flags or config file
- Save annotated video clips for flagged events
- Add unit tests for logging and alert logic
- Support multiple camera indices and remote streams
