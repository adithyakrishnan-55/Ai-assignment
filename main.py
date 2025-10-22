from utils.detection import ObjectDetector
from utils.tracker import create_tracker, update_tracks
from utils.counter import FootfallCounter
import cv2
import logging
import numpy as np

VIDEO_SOURCE = "data/input.mp4"
OUTPUT_PATH = "data/output.avi"

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")

def main():
    cap = cv2.VideoCapture(VIDEO_SOURCE)
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = int(cap.get(cv2.CAP_PROP_FPS))
    out = cv2.VideoWriter(OUTPUT_PATH, cv2.VideoWriter_fourcc(*"XVID"), fps, (width, height))

    detector = ObjectDetector()
    tracker = create_tracker()
    counter = FootfallCounter(line_y=int(height/2))

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        detections = detector.detect(frame)
        tracks = update_tracks(tracker, detections)
        counter.update(tracks)
        counter.draw(frame)

        # Draw bounding boxes
        for x1, y1, x2, y2, track_id in tracks:
            cv2.rectangle(frame, (int(x1), int(y1)), (int(x2), int(y2)), (255, 0, 0), 2)
            cv2.putText(frame, f"ID {int(track_id)}", (int(x1), int(y1)-10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 0), 2)

        out.write(frame)
        cv2.imshow("Footfall Counter", frame)
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

    cap.release()
    out.release()
    cv2.destroyAllWindows()
    logging.info(f"Processing complete! Output saved to {OUTPUT_PATH}")
    logging.info(f"Final Counts → In: {counter.count_in}, Out: {counter.count_out}")

if __name__ == "__main__":
    main()
