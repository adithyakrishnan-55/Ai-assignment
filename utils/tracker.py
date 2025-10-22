from sort.sort import Sort
import numpy as np

def create_tracker(max_age=30, min_hits=3, iou_threshold=0.3):
    """Initializes and returns a SORT tracker."""
    return Sort(max_age=max_age, min_hits=min_hits, iou_threshold=iou_threshold)

def update_tracks(tracker, detections):
    """Updates the tracker and returns tracked objects."""
    if len(detections) == 0:
        return np.empty((0, 5))
    return tracker.update(detections)
