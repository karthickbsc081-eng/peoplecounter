# Real-Time People Detection and Occupancy Monitoring System

A computer vision application that detects, counts, and monitors people in real time using YOLOv5, OpenCV, and PyTorch. The system processes live webcam feeds, removes duplicate detections, tracks occupancy levels, and logs crowd statistics for analysis.

## Features

- Real-time people detection using YOLOv5
- Live occupancy counting from webcam feed
- IoU-based duplicate suppression for improved accuracy
- Occupancy threshold monitoring and warning alerts
- FPS tracking and performance monitoring
- CSV-based logging of people count and confidence scores
- Automatic GPU acceleration when CUDA is available

## Tech Stack

- Python
- OpenCV
- PyTorch
- YOLOv5
- NumPy

## Project Workflow

1. Capture live video stream from webcam
2. Detect people using YOLOv5
3. Remove duplicate detections using IoU filtering
4. Count unique individuals in each frame
5. Display occupancy statistics and confidence scores
6. Log occupancy data and detection metrics to CSV

## Configuration

You can modify the following parameters in the script:

- `CONFIDENCE` – Detection confidence threshold
- `MAX_OCCUPANCY` – Maximum occupancy limit
- `LOG_INTERVAL` – CSV logging interval
- `CAMERA_INDEX` – Webcam source selection

## Output

The system provides:

- Real-time people count
- Bounding boxes around detected individuals
- Detection confidence scores
- Occupancy warnings
- CSV logs containing:
  - Timestamp
  - Average people count
  - Detection confidence scores
  - Accuracy samples

## Future Improvements

- Person tracking across frames
- Multi-camera support
- Dashboard visualization
- Web deployment using Streamlit
- Occupancy trend analytics

## Author

Anjali Chahal