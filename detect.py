import csv
from ultralytics import YOLO

model = YOLO("ball.pt")      # yolo trained on volleyballs

with open("detections.csv", "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["frame", "cls", "conf", "x", "y", "w", "h"])
    # low conf on purpose, its easier to filter later than to run yolo again
    for i, r in enumerate(model("test.mp4", imgsz=1280, conf=0.1, stream=True, verbose=False)):
        for (x, y, bw, bh), c in zip(r.boxes.xywh.tolist(), r.boxes.conf.tolist()):
            w.writerow([i, "ball", round(c, 3), round(x, 1), round(y, 1), round(bw, 1), round(bh, 1)])
