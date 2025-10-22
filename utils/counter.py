import cv2

class FootfallCounter:
    def __init__(self, line_y):
        self.line_y = line_y
        self.count_in = 0
        self.count_out = 0
        self.centroid_memory = {}
        self.counted_ids = set()

    def update(self, tracks):
        for track in tracks:
            if len(track) < 5:
                continue
            x1, y1, x2, y2, track_id = map(int, track)
            cy = int((y1 + y2)/2)

            if track_id in self.centroid_memory:
                prev_y = self.centroid_memory[track_id]
                if track_id not in self.counted_ids:
                    if prev_y < self.line_y <= cy:
                        self.count_in += 1
                        self.counted_ids.add(track_id)
                    elif prev_y > self.line_y >= cy:
                        self.count_out += 1
                        self.counted_ids.add(track_id)

            self.centroid_memory[track_id] = cy

    def draw(self, frame):
        # Draw line
        cv2.line(frame, (0, self.line_y), (frame.shape[1], self.line_y), (0, 255, 255), 2)
        # Draw counts
        cv2.putText(frame, f"IN: {self.count_in}", (10, 40), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
        cv2.putText(frame, f"OUT: {self.count_out}", (10, 80), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)
