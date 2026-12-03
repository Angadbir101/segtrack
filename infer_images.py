
import argparse
import glob
import json
import os

import cv2
import numpy as np

from src.pipeline import YOLOPipeline
from src.viz import color_for, draw_detections, pipeline_panel


def mask_polygon(m):
    cnts, _ = cv2.findContours(m.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not cnts:
        return []
    c = max(cnts, key=cv2.contourArea)
    c = cv2.approxPolyDP(c, 1.5, True)  # Douglas-Peucker simplification
    return c.reshape(-1, 2).tolist()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", default="assets")
    ap.add_argument("--weights", default="weights/yolov8n-seg.pt")
    ap.add_argument("--conf", type=float, default=0.25)
    ap.add_argument("--iou", type=float, default=0.45)
    ap.add_argument("--out", default="outputs/images")
    a = ap.parse_args()

    if os.path.isdir(a.source):
        paths = sorted(p for ext in ("jpg", "jpeg", "png", "bmp")
                       for p in glob.glob(os.path.join(a.source, f"*.{ext}")))
    else:
        paths = [a.source]
    os.makedirs(a.out, exist_ok=True)
    pipe = YOLOPipeline(a.weights, conf=a.conf, iou=a.iou)
    report = {}

    for p in paths:
        img = cv2.imread(p)
        if img is None:
            continue
        r = pipe(img)
        stem = os.path.splitext(os.path.basename(p))[0]
        cv2.imwrite(os.path.join(a.out, f"{stem}_result.jpg"),
                    draw_detections(img, r.boxes, r.scores, r.classes, r.names, masks=r.masks))
        cv2.imwrite(os.path.join(a.out, f"{stem}_stages.jpg"), pipeline_panel(r))
        dets = []
        if r.masks is not None:
            idmap = np.zeros_like(img)
            for i, m in enumerate(r.masks):
                idmap[m] = color_for(i)
            cv2.imwrite(os.path.join(a.out, f"{stem}_masks.png"), idmap)
        for i in range(len(r.scores)):
            d = {"class": r.names[int(r.classes[i])], "score": round(float(r.scores[i]), 4),
                 "box_xyxy": [round(float(v), 1) for v in r.boxes[i]]}
            if r.masks is not None:
                d["mask_area_px"] = int(r.masks[i].sum())
                d["polygon"] = mask_polygon(r.masks[i])
            dets.append(d)
        report[os.path.basename(p)] = {"detections": dets, "timings_ms": r.timings}
        summary = ", ".join(f"{d['class']} {d['score']:.2f}" for d in dets)
        print(f"{os.path.basename(p)}: {len(dets)} objects [{summary}]  "
              f"({sum(r.timings.values()):.0f} ms)")

    with open(os.path.join(a.out, "detections.json"), "w") as f:
        json.dump(report, f, indent=1)
    print("saved results to", a.out)


if __name__ == "__main__":
    main()
