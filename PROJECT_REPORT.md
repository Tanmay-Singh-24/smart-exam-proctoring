# Project Report: AI-Based Smart Exam Proctoring System

## 1. Abstract
This project implements a real-time smart proctoring system using computer vision. A single webcam feed is analyzed to detect face presence, attention (through eye gaze), and mobile phone usage. Suspicious events are displayed live and logged with timestamps.

## 2. Problem Statement
Online assessments need lightweight, real-time monitoring to reduce malpractice signals such as:
- Candidate absence from frame
- Presence of multiple people
- Looking away from screen repeatedly
- Mobile phone usage during the exam

The objective was to build a modular pipeline that can run locally on a laptop with standard webcam hardware.

## 3. Approach
### 3.1 System Design
The solution is split into independent modules and an integrated runtime:
- `face_detection.py`: detects and counts faces using OpenCV Haar Cascade
- `eye_tracking.py`: estimates gaze direction from MediaPipe iris and eye-corner landmarks
- `phone_detection.py`: detects cell phones using YOLOv8 (`yolov8n.pt`)
- `logger.py`: logs violations to file with timestamps
- `main.py`: combines all modules into one live proctoring pipeline

### 3.2 Core Detection Logic
1. Face detection:
- If no face is found, raise `No face detected`
- If more than one face is found, raise `Multiple people detected`

2. Eye-gaze based attention:
- Compute iris center and normalize horizontally between eye corners
- Use average left/right eye gaze ratio
- Mark as `Looking Away` when ratio is outside threshold `[0.30, 0.70]`

3. Phone detection:
- Run YOLOv8 and filter detections for class `cell phone`
- Apply confidence threshold (`>= 0.35`)
- Raise `Mobile phone detected` when present

4. Violation logging:
- Events are written to `violations.log` as `[HH:MM:SS] Event`
- Cooldown (5 seconds) prevents repeated spam for same alert type

### 3.3 Performance Considerations
- YOLO inference is run every 3rd frame in `main.py`
- Cached phone detections are reused between YOLO frames
- This helps maintain smoother FPS on regular laptops

## 4. Tools and Technologies
- Python 3.14 virtual environment
- OpenCV (`opencv-python`)
- MediaPipe (`mediapipe`)
- NumPy (`numpy`)
- Ultralytics YOLO (`ultralytics`)

## 5. Implementation Findings
### 5.1 Functional Findings
- Integrated pipeline successfully combines all three checks in a single camera stream.
- Live alert overlay improves explainability for operators.
- Timestamped logging provides basic audit trace of suspicious behavior.

### 5.2 Technical Findings
- Haar Cascade is fast and lightweight for frontal face count checks.
- MediaPipe landmark-based gaze ratio gives practical, low-cost attention estimation.
- YOLOv8n provides useful object detection accuracy while staying lightweight.
- Frame-skipping for YOLO provides better real-time responsiveness.

### 5.3 Limitations Observed
- Eye-gaze thresholding is heuristic and may vary with camera angle/lighting.
- Haar cascade can be less robust than deep face detectors for non-frontal poses.
- Phone detection confidence can vary under occlusion or low light.
- Current system logs events but does not yet store evidence frames/video.

## 6. Validation Summary
The project was run locally through `main.py` and module-level scripts. Expected behavior was observed:
- Correct display of face count and warning conditions
- Attention alert generation for off-center gaze
- Phone detection alerts on `cell phone` class detections
- Log file updates with timestamped entries

## 7. Conclusion
The project demonstrates a practical baseline smart proctoring solution using accessible CV components. It is modular, real-time, and suitable as a foundation for further research or product hardening.

## 8. Future Work
- Add calibration phase for user-specific gaze thresholds
- Replace Haar with stronger face detector (e.g., DNN-based)
- Save annotated snapshots for each violation event
- Add configuration file/CLI for thresholds and camera settings
- Add unit/integration tests and evaluation metrics (precision/recall)
