"""
main.py
-------
Footfall Counter for side-mounted cameras using YOLOv8 and SORT tracker.
"""

import cv2
import numpy as np
from ultralytics import YOLO
from sort.sort import Sort

# ===== Configurations =====
VIDEO_SOURCE = "/dev/video2"      # change to your camera index or video path
MODEL_PATH = "yolov8n.pt"         # YOLOv8 lightweight model
LINE_POSITION_RATIO = 0.5          # vertical line at middle of frame
DIRECTION_LABELS = {"right": "IN", "left": "OUT"}  # define IN/OUT labels

# ===== Initialize YOLO Model =====
print("[INFO] Loading YOLOv8 model...")
model = YOLO(MODEL_PATH)

# ===== Initialize Video Capture =====
cap = cv2.VideoCapture(VIDEO_SOURCE)
if not cap.isOpened():
    print(f"[ERROR] Cannot open video/camera: {VIDEO_SOURCE}")
    exit()

width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
line_x = int(width * LINE_POSITION_RATIO)  # vertical line x-position

# ===== Initialize Tracker & Variables =====
tracker = Sort(max_age=30, min_hits=3, iou_threshold=0.3)
centroid_memory = {}  # store previous X position per ID
counts = {"IN": 0, "OUT": 0}
counted_ids = set()

print("[INFO] Starting video feed... Press 'q' to quit.")

while True:
    ret, frame = cap.read()
    if not ret:
        print("[WARN] Failed to grab frame")
        break

    # ===== YOLO Detection =====
    results = model(frame)
    detections = []
    for r in results:
        for box in r.boxes:
            if int(box.cls[0]) == 0:  # class 0 = 'person'
                x1, y1, x2, y2 = map(int, box.xyxy[0])
                conf = float(box.conf[0])
                detections.append([x1, y1, x2, y2, conf])

    detections = np.array(detections) if detections else np.empty((0, 5))

    # ===== Update Tracker =====
    tracks = tracker.update(detections)

    # ===== Draw Vertical Counting Line =====
    cv2.line(frame, (line_x, 0), (line_x, height), (0, 255, 0), 2)

    # ===== Process Tracks and Count =====
    for track in tracks:
        x1, y1, x2, y2, track_id = map(int, track)
        cx = (x1 + x2) // 2

        # Draw bounding box + ID
        cv2.rectangle(frame, (x1, y1), (x2, y2), (255, 0, 0), 2)
        cv2.putText(frame, f"ID {track_id}", (x1, y1 - 10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 1)

        # Counting logic for vertical line
        if track_id in centroid_memory:
            prev_cx = centroid_memory[track_id]
            if track_id not in counted_ids:
                # Moving right
                if prev_cx < line_x <= cx:
                    counts["IN"] += 1
                    counted_ids.add(track_id)
                # Moving left
                elif prev_cx > line_x >= cx:
                    counts["OUT"] += 1
                    counted_ids.add(track_id)

        centroid_memory[track_id] = cx

    # ===== Display Counts =====
    cv2.putText(frame, f"IN: {counts['IN']}", (10, 40),
                cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
    cv2.putText(frame, f"OUT: {counts['OUT']}", (10, 80),
                cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)

    # ===== Show Video =====
    cv2.imshow("Footfall Counter", frame)
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

# ===== Cleanup =====
cap.release()
cv2.destroyAllWindows()
print(f"[INFO] Counting stopped. IN: {counts['IN']} | OUT: {counts['OUT']}")
