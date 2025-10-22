import numpy as np
from ultralytics import YOLO

class ObjectDetector:
    def __init__(self, model_path="yolov8n.pt", class_id=0):
        self.model = YOLO(model_path)
        self.class_id = class_id  # typically 0 = person

    def detect(self, frame):
        results = self.model(frame)
        detections = []
        for r in results:
            for box in r.boxes:
                if int(box.cls[0]) == self.class_id:
                    x1, y1, x2, y2 = map(int, box.xyxy[0])
                    conf = float(box.conf[0])
                    detections.append([x1, y1, x2, y2, conf])
        return np.array(detections) if detections else np.empty((0, 5))
